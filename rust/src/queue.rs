//! Durable SQLite job queue — the same schema and state machine as
//! `audio_transcribe/worker.py`, so Rust and Python share one queue file.

use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context, Result};
use chrono::{SecondsFormat, TimeZone, Utc};
use rusqlite::{params, Connection, OptionalExtension, Row};

fn now_iso() -> String {
    Utc::now().to_rfc3339_opts(SecondsFormat::Micros, false)
}

fn unix_now() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_secs_f64())
        .unwrap_or(0.0)
}

/// One row of the `jobs` table.
#[derive(Debug, Clone, PartialEq)]
pub struct Job {
    pub id: i64,
    pub input_path: String,
    pub output_dir: String,
    pub profile: String,
    pub status: String,
    pub attempts: i64,
    pub max_attempts: i64,
    pub available_at: f64,
    pub created_at: String,
    pub updated_at: String,
    pub last_error: Option<String>,
}

fn row_to_job(row: &Row<'_>) -> rusqlite::Result<Job> {
    Ok(Job {
        id: row.get("id")?,
        input_path: row.get("input_path")?,
        output_dir: row.get("output_dir")?,
        profile: row.get("profile")?,
        status: row.get("status")?,
        attempts: row.get("attempts")?,
        max_attempts: row.get("max_attempts")?,
        available_at: row.get("available_at")?,
        created_at: row.get("created_at")?,
        updated_at: row.get("updated_at")?,
        last_error: row.get("last_error")?,
    })
}

/// A transactional queue safe for multiple worker processes.
pub struct JobQueue {
    path: PathBuf,
}

impl JobQueue {
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .with_context(|| format!("create {}", parent.display()))?;
        }
        let queue = Self { path };
        let connection = queue.connect()?;
        connection.execute_batch("PRAGMA journal_mode=WAL")?;
        connection.execute_batch(
            "CREATE TABLE IF NOT EXISTS jobs (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                input_path TEXT NOT NULL,
                output_dir TEXT NOT NULL,
                profile TEXT NOT NULL DEFAULT 'default',
                status TEXT NOT NULL DEFAULT 'queued',
                attempts INTEGER NOT NULL DEFAULT 0,
                max_attempts INTEGER NOT NULL DEFAULT 3,
                available_at REAL NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                last_error TEXT,
                UNIQUE(input_path, output_dir)
            );
            CREATE INDEX IF NOT EXISTS jobs_ready ON jobs(status, available_at, id);",
        )?;
        Ok(queue)
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    fn connect(&self) -> Result<Connection> {
        let connection = Connection::open(&self.path)?;
        connection.busy_timeout(std::time::Duration::from_secs(30))?;
        Ok(connection)
    }

    /// Add a job idempotently and return its id.
    pub fn enqueue(
        &self,
        input_path: &Path,
        output_dir: &Path,
        profile: &str,
        max_attempts: i64,
    ) -> Result<i64> {
        if !input_path.is_file() {
            anyhow::bail!("file not found: {}", input_path.display());
        }
        if max_attempts < 1 {
            anyhow::bail!("max_attempts must be at least 1");
        }
        let input = std::fs::canonicalize(input_path).with_context(|| "resolve input path")?;
        let output = absolute(output_dir)?;
        let now = now_iso();
        let connection = self.connect()?;
        connection.execute(
            "INSERT OR IGNORE INTO jobs
             (input_path, output_dir, profile, max_attempts, available_at, created_at, updated_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
            params![
                input.display().to_string(),
                output.display().to_string(),
                profile,
                max_attempts,
                unix_now(),
                now,
                now
            ],
        )?;
        let id: i64 = connection.query_row(
            "SELECT id FROM jobs WHERE input_path = ?1 AND output_dir = ?2",
            params![input.display().to_string(), output.display().to_string()],
            |row| row.get(0),
        )?;
        Ok(id)
    }

    /// Atomically claim the next ready job.
    pub fn claim(&self) -> Result<Option<Job>> {
        let mut connection = self.connect()?;
        let transaction =
            connection.transaction_with_behavior(rusqlite::TransactionBehavior::Immediate)?;
        let id: Option<i64> = transaction
            .query_row(
                "SELECT id FROM jobs WHERE status = 'queued' AND available_at <= ?1 ORDER BY id LIMIT 1",
                params![unix_now()],
                |row| row.get(0),
            )
            .optional()?;
        let Some(id) = id else {
            transaction.commit()?;
            return Ok(None);
        };
        transaction.execute(
            "UPDATE jobs SET status = 'running', attempts = attempts + 1, updated_at = ?1 WHERE id = ?2",
            params![now_iso(), id],
        )?;
        transaction.commit()?;
        self.get(id)
    }

    pub fn complete(&self, job_id: i64) -> Result<()> {
        let connection = self.connect()?;
        connection.execute(
            "UPDATE jobs SET status = 'complete', updated_at = ?1, last_error = NULL WHERE id = ?2",
            params![now_iso(), job_id],
        )?;
        Ok(())
    }

    /// Retry with exponential backoff or move a job to the dead-letter state.
    pub fn fail(&self, job_id: i64, error: &str, base_delay_s: f64) -> Result<String> {
        let job = self
            .get(job_id)?
            .with_context(|| format!("no job {job_id}"))?;
        let status = if job.attempts >= job.max_attempts {
            "dead"
        } else {
            "queued"
        };
        let delay = if status == "dead" {
            0.0
        } else {
            base_delay_s * 2_f64.powi((job.attempts - 1).max(0) as i32)
        };
        let truncated: String = error
            .chars()
            .rev()
            .take(4000)
            .collect::<String>()
            .chars()
            .rev()
            .collect();
        let connection = self.connect()?;
        connection.execute(
            "UPDATE jobs SET status = ?1, available_at = ?2, updated_at = ?3, last_error = ?4 WHERE id = ?5",
            params![status, unix_now() + delay, now_iso(), truncated, job_id],
        )?;
        Ok(status.to_string())
    }

    /// Return abandoned running jobs to the queue after a worker crash.
    pub fn recover_stale(&self, older_than_s: f64) -> Result<usize> {
        let cutoff = Utc
            .timestamp_opt((unix_now() - older_than_s) as i64, 0)
            .single()
            .unwrap_or_else(Utc::now)
            .to_rfc3339_opts(SecondsFormat::Micros, false);
        let connection = self.connect()?;
        let changed = connection.execute(
            "UPDATE jobs SET status = 'queued', available_at = ?1, updated_at = ?2
             WHERE status = 'running' AND updated_at < ?3",
            params![unix_now(), now_iso(), cutoff],
        )?;
        Ok(changed)
    }

    /// Explicitly move a failed/dead job back to the ready queue.
    pub fn retry(&self, job_id: i64) -> Result<()> {
        if self.get(job_id)?.is_none() {
            anyhow::bail!("no job {job_id}");
        }
        let connection = self.connect()?;
        connection.execute(
            "UPDATE jobs SET status = 'queued', available_at = ?1, updated_at = ?2, last_error = NULL WHERE id = ?3",
            params![unix_now(), now_iso(), job_id],
        )?;
        Ok(())
    }

    pub fn get(&self, job_id: i64) -> Result<Option<Job>> {
        let connection = self.connect()?;
        Ok(connection
            .query_row(
                "SELECT * FROM jobs WHERE id = ?1",
                params![job_id],
                row_to_job,
            )
            .optional()?)
    }

    pub fn list(&self, status: Option<&str>, limit: i64) -> Result<Vec<Job>> {
        let connection = self.connect()?;
        let mut jobs = Vec::new();
        match status {
            Some(status) => {
                let mut statement = connection
                    .prepare("SELECT * FROM jobs WHERE status = ?1 ORDER BY id DESC LIMIT ?2")?;
                let rows = statement.query_map(params![status, limit], row_to_job)?;
                for row in rows {
                    jobs.push(row?);
                }
            }
            None => {
                let mut statement =
                    connection.prepare("SELECT * FROM jobs ORDER BY id DESC LIMIT ?1")?;
                let rows = statement.query_map(params![limit], row_to_job)?;
                for row in rows {
                    jobs.push(row?);
                }
            }
        }
        Ok(jobs)
    }

    pub fn counts(&self) -> Result<Vec<(String, i64)>> {
        let connection = self.connect()?;
        let mut statement =
            connection.prepare("SELECT status, COUNT(*) FROM jobs GROUP BY status")?;
        let rows = statement.query_map([], |row| {
            Ok((row.get::<_, String>(0)?, row.get::<_, i64>(1)?))
        })?;
        let mut counts = Vec::new();
        for row in rows {
            counts.push(row?);
        }
        Ok(counts)
    }

    /// Return queue state suitable for monitoring.
    pub fn health(&self) -> Result<QueueHealth> {
        let connection = self.connect()?;
        let integrity: String = connection.query_row("PRAGMA quick_check", [], |row| row.get(0))?;
        let jobs = self.counts()?;
        let dead = jobs
            .iter()
            .find(|(status, _)| status == "dead")
            .map(|(_, count)| *count)
            .unwrap_or(0);
        Ok(QueueHealth {
            ok: integrity == "ok" && dead == 0,
            integrity,
            jobs,
        })
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct QueueHealth {
    pub ok: bool,
    pub integrity: String,
    pub jobs: Vec<(String, i64)>,
}

fn absolute(path: &Path) -> Result<PathBuf> {
    if path.is_absolute() {
        Ok(path.to_path_buf())
    } else {
        Ok(std::env::current_dir()?.join(path))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn audio(dir: &Path, name: &str) -> PathBuf {
        let path = dir.join(name);
        std::fs::write(&path, b"audio").expect("write audio");
        path
    }

    #[test]
    fn enqueue_is_idempotent_and_claims_once() {
        let directory = tempfile::tempdir().expect("tempdir");
        let queue = JobQueue::open(directory.path().join("jobs.sqlite3")).expect("open");
        let input = audio(directory.path(), "meeting.m4a");
        let output = directory.path().join("out");
        let first = queue
            .enqueue(&input, &output, "default", 3)
            .expect("enqueue");
        let second = queue
            .enqueue(&input, &output, "default", 3)
            .expect("enqueue again");
        assert_eq!(first, second);
        assert_eq!(
            queue.counts().expect("counts"),
            vec![("queued".to_string(), 1)]
        );

        let claimed = queue.claim().expect("claim").expect("one job");
        assert_eq!(claimed.status, "running");
        assert_eq!(claimed.attempts, 1);
        assert!(queue.claim().expect("claim again").is_none());
    }

    #[test]
    fn interrupted_running_job_is_recovered_not_duplicated() {
        let directory = tempfile::tempdir().expect("tempdir");
        let queue = JobQueue::open(directory.path().join("jobs.sqlite3")).expect("open");
        let input = audio(directory.path(), "meeting.wav");
        queue
            .enqueue(&input, &directory.path().join("out"), "default", 3)
            .expect("enqueue");
        let claimed = queue.claim().expect("claim").expect("job");

        assert_eq!(queue.recover_stale(3600.0).expect("recover"), 0);
        let connection = Connection::open(queue.path()).expect("open sqlite");
        connection
            .execute(
                "UPDATE jobs SET updated_at = '2000-01-01T00:00:00.000000+00:00' WHERE id = ?1",
                params![claimed.id],
            )
            .expect("age the job");
        assert_eq!(queue.recover_stale(3600.0).expect("recover"), 1);
        assert_eq!(queue.list(None, 10).expect("list").len(), 1);
        assert_eq!(queue.claim().expect("claim").expect("job").attempts, 2);
    }

    #[test]
    fn failure_backs_off_then_dies() {
        let directory = tempfile::tempdir().expect("tempdir");
        let queue = JobQueue::open(directory.path().join("jobs.sqlite3")).expect("open");
        let input = audio(directory.path(), "meeting.wav");
        queue
            .enqueue(&input, &directory.path().join("out"), "default", 2)
            .expect("enqueue");

        let job = queue.claim().expect("claim").expect("job");
        assert_eq!(queue.fail(job.id, "boom", 30.0).expect("fail"), "queued");
        let failed = queue.get(job.id).expect("get").expect("job");
        assert!(failed.available_at > unix_now() + 25.0);

        let connection = Connection::open(queue.path()).expect("open sqlite");
        connection
            .execute(
                "UPDATE jobs SET available_at = 0 WHERE id = ?1",
                params![job.id],
            )
            .expect("make ready");
        queue.claim().expect("claim").expect("job");
        assert_eq!(
            queue.fail(job.id, "boom again", 30.0).expect("fail"),
            "dead"
        );
        assert!(!queue.health().expect("health").ok);
        queue.retry(job.id).expect("retry");
        assert_eq!(
            queue.get(job.id).expect("get").expect("job").status,
            "queued"
        );
    }
}
