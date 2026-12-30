//! The window loads GigaAM twice (live worker, then import) in one process, and `ort` allows a
//! single environment per process. A second load used to fail, so the import silently dropped to
//! whisper — this pins the fix. Skipped when the export is not installed on the machine.

#[test]
fn the_model_can_be_loaded_twice_in_one_process() {
    if !audio_transcribe::asr_gigaam::is_installed() {
        eprintln!("GigaAM-v4 export is not installed: skipped");
        return;
    }
    let directory = audio_transcribe::asr_gigaam::model_dir();
    let first = audio_transcribe::asr_gigaam::GigaAm::load(&directory);
    assert!(first.is_ok(), "первая загрузка: {:?}", first.err());
    let second = audio_transcribe::asr_gigaam::GigaAm::load(&directory);
    assert!(
        second.is_ok(),
        "вторая загрузка в том же процессе: {:?}",
        second.err()
    );
}
