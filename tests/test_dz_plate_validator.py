from src.postprocess.dz_plate_validator import (
    clean_plate_digits,
    parse_dz_plate,
    vote_track_plates,
)


def test_parse_valid_6_and_5_digit_algerian_plates():
    p6 = parse_dz_plate("123456 122 25")
    assert p6 is not None
    assert p6.formatted == "123456-122-25"
    assert p6.wilaya == "25"

    p5 = parse_dz_plate("98421-118-16")
    assert p5 is not None
    assert p5.formatted == "98421-118-16"
    assert p5.vehicle_type == "1"


def test_ocr_confusion_cleanup_and_invalid_wilaya_rejection():
    assert clean_plate_digits("I2345O-122-2S") == "12345012225"
    assert parse_dz_plate("I2345O-122-2S").formatted == "123450-122-25"

    # Wilaya 99 and 00 are invalid in Algeria (valid range: 01..58)
    assert parse_dz_plate("123456-122-99") is None
    assert parse_dz_plate("123456-122-00") is None
    # Vehicle type 0 is invalid
    assert parse_dz_plate("123456-022-25") is None


def test_multi_frame_voting_recovers_true_plate():
    reads = [
        ("123456 122 25", 0.92),
        ("123458 122 25", 0.65),  # single-digit glare glitch
        ("123456 122 25", 0.88),
        ("BAD_NOISE", 0.40),
    ]
    result = vote_track_plates(reads, min_votes=2)
    assert result is not None
    plate, score = result
    assert plate.formatted == "123456-122-25"
    assert score > 0.9
