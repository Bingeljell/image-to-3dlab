from image_to_3dlab.phase_timings import phase_seconds, timing_line


def test_read_the_latest_valid_timing_summary():
    first = timing_line({"model_load": 1.01234})
    last = timing_line({"step_work": 5.25, "export": 0})
    assert phase_seconds(f"{first}\nordinary log\n{last}\nPhase times (s): invalid") == {
        "model_load": 1.012, "step_work": 5.25, "export": 0,
    }


def test_skip_invalid_durations():
    line = 'Phase times (s): {"bad": -1, "also_bad": true, "infinite": 1e999, "good": 2}'
    assert phase_seconds(line) == {"good": 2}
