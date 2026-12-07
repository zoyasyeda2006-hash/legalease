import pytest

from languages import detect_language, detect_requested_language, whisper_detected_language


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("ನನಗೆ ಕಾನೂನು ಸಹಾಯ ಬೇಕು", "kn"),
        ("मुझे कानूनी मदद चाहिए", "hi"),
        ("मला कायदेशीर मदत हवी आहे", "mr"),
        ("నాకు న్యాయ సహాయం కావాలి", "te"),
        ("I need help understanding my agreement", "en"),
        ("mujhe legal advice chahiye", "hi"),
    ],
)
def test_detect_language_for_supported_examples(text: str, expected: str) -> None:
    assert detect_language(text) == expected


def test_detect_language_uses_supported_fallback_for_nonlinguistic_text() -> None:
    assert detect_language("12345", fallback="kn") == "kn"
    assert detect_language("12345", fallback="unsupported") == "en"


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("kananda", "kn"),
        ("Please answer in Kannada", "kn"),
        ("I would prefer Bengali please", "bn"),
        ("I need information about the Kannada Act", None),
    ],
)
def test_detect_explicit_language_preference(text: str, expected: str | None) -> None:
    assert detect_requested_language(text) == expected


def test_whisper_language_names_map_to_application_codes() -> None:
    assert whisper_detected_language("Kannada") == "kn"
    assert whisper_detected_language("Punjabi") == "pa"
    assert whisper_detected_language("unknown-language") is None
