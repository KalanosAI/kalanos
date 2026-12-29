"""Verifies the MCAP image decoder: JPEG and PNG told apart by their bytes,
raw `rgb8`, `bgr8` and `mono8` rows read past their padding,
Foxglove images read alike in CDR, protobuf and JSON,
the same pixels back from every form, an unsupported encoding named,
and a frame that fails in a supported encoding told apart from one.
"""

# ░█░░░▀█▀░█▀▄░█▀▄░█▀█░█▀▄░▀█▀░█▀▀░█▀▀
# ░█░░░░█░░█▀▄░█▀▄░█▀█░█▀▄░░█░░█▀▀░▀▀█
# ░▀▀▀░▀▀▀░▀▀░░▀░▀░▀░▀░▀░▀░▀▀▀░▀▀▀░▀▀▀

# Built-in
from types import SimpleNamespace

# External
import cv2
import numpy
import pytest
from upath import UPath

# Internal
from kalanos.analysis.adapters.mcap.images import (
    COMPRESSED_IMAGE,
    IMAGE,
    BagImagePayload,
    UnsupportedImageEncoding,
    decode_rgb,
)
from kalanos.analysis.adapters.video import (
    DecodeFailed,
    DecodeLimitReached,
    FrameDecodeFailed,
)

# Local
from helpers import raw_image, shapes_scene, write_foxglove_bag, write_image_bag


# ░█▀▀░█▀█░█▀█░█▀▀░▀█▀░█▀█░█▀█░▀█▀░█▀▀
# ░█░░░█░█░█░█░▀▀█░░█░░█▀█░█░█░░█░░▀▀█
# ░▀▀▀░▀▀▀░▀░▀░▀▀▀░░▀░░▀░▀░▀░▀░░▀░░▀▀▀

# Every pixel and channel differs, so a channel swap or a row shift changes the image.
_RGB = (numpy.arange(8 * 6 * 3).reshape(6, 8, 3) * 5 % 256).astype(numpy.uint8)
_GRAY = _RGB[..., 0]

# JPEG cannot hold `_RGB`'s hard edges, so it gets smooth gradients per channel:
# decoded right it is within 1 of the source, with red and blue swapped about 58 off.
_ROWS, _COLUMNS = numpy.mgrid[0:24, 0:32]
_SMOOTH_RGB = numpy.dstack(
    [_COLUMNS * 8, _ROWS * 10, numpy.full_like(_COLUMNS, 200)]
).astype(numpy.uint8)

_TOPIC = "/camera/color/image_raw"


# ░█▄█░█▀▀░▀█▀░█░█░█▀█░█▀▄░█▀▀
# ░█░█░█▀▀░░█░░█▀█░█░█░█░█░▀▀█
# ░▀░▀░▀▀▀░░▀░░▀░▀░▀▀▀░▀▀░░▀▀▀


def _encoded(image: numpy.ndarray, extension: str) -> bytes:
    """Encode an RGB image as an image file.

    Parameters
    ----------
    image : numpy.ndarray
        `(height, width, 3)` uint8 RGB.
    extension : str
        `.jpg` or `.png`.

    Returns
    -------
    bytes
        The file's bytes.
    """

    ok, buffer = cv2.imencode(extension, cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    assert ok
    return buffer.tobytes()


def _first_frame(tmp_path, schema_name: str, fields: dict) -> numpy.ndarray:
    """Write a one-frame bag and decode its frame through the payload.

    Parameters
    ----------
    tmp_path : Path
        Where to write the bag.
    schema_name : str
        `IMAGE` or `COMPRESSED_IMAGE`.
    fields : dict
        The message's fields other than `header`.

    Returns
    -------
    numpy.ndarray
        The frame as RGB.
    """

    path = tmp_path / "camera.mcap"
    write_image_bag(path, schema_name, [fields], topic=_TOPIC)
    payload = BagImagePayload(
        path=UPath(path), topic=_TOPIC, schema_name=schema_name, frame_count=1
    )
    return payload.rgb_frame(0)


# ░▀█▀░█▀▀░█▀▀░▀█▀░█▀▀
# ░░█░░█▀▀░▀▀█░░█░░▀▀█
# ░░▀░░▀▀▀░▀▀▀░░▀░░▀▀▀


@pytest.mark.parametrize(
    ("format_", "extension"),
    [
        ("jpeg", ".jpg"),
        ("bgr8; jpeg compressed bgr8", ".jpg"),
        ("png", ".png"),
        # The format says JPEG but the bytes are PNG: the bytes decide.
        ("jpeg", ".png"),
    ],
)
def test_compressed_frames_decode_whatever_the_format_says(
    tmp_path, format_, extension
):
    """Verify a compressed frame decodes by its bytes: exact as PNG, close as JPEG."""

    source = _RGB if extension == ".png" else _SMOOTH_RGB
    frame = _first_frame(
        tmp_path,
        COMPRESSED_IMAGE,
        {"format": format_, "data": _encoded(source, extension)},
    )

    assert frame.shape == source.shape and frame.dtype == numpy.uint8
    if extension == ".png":
        assert numpy.array_equal(frame, source)
    else:
        assert numpy.abs(frame.astype(int) - source.astype(int)).mean() < 3


def _raw_pixels(encoding: str) -> tuple[numpy.ndarray, numpy.ndarray]:
    """Return `_RGB` laid out in a raw encoding, and the RGB it must decode to."""

    if encoding == "mono8":
        return _GRAY[..., None], numpy.repeat(_GRAY[..., None], 3, axis=2)
    if encoding == "bgr8":
        return _RGB[..., ::-1], _RGB
    return _RGB, _RGB


@pytest.mark.parametrize("encoding", ["rgb8", "bgr8", "mono8"])
def test_raw_frames_decode_with_row_padding(tmp_path, encoding):
    """Verify a raw frame reads past each row's padding and comes back as exact RGB."""

    pixels, expected = _raw_pixels(encoding)

    frame = _first_frame(tmp_path, IMAGE, raw_image(pixels, encoding, padding=4))

    assert frame.flags.c_contiguous
    assert numpy.array_equal(frame, expected)


@pytest.mark.parametrize("encoding", ["rgb8", "bgr8", "mono8"])
@pytest.mark.parametrize(
    ("message_encoding", "schema_name"),
    [
        ("cdr", "foxglove_msgs/msg/RawImage"),
        ("protobuf", "foxglove.RawImage"),
        ("json", "foxglove.RawImage"),
    ],
)
def test_foxglove_raw_frames_decode_to_exact_rgb(
    tmp_path, message_encoding, schema_name, encoding
):
    """Verify a Foxglove raw frame comes back as exact RGB in each message encoding."""

    pixels, expected = _raw_pixels(encoding)
    path = tmp_path / "camera.mcap"
    write_foxglove_bag(
        path, message_encoding, [raw_image(pixels, encoding, padding=4)], topic=_TOPIC
    )
    payload = BagImagePayload(
        path=UPath(path), topic=_TOPIC, schema_name=schema_name, frame_count=1
    )

    assert numpy.array_equal(payload.rgb_frame(0), expected)


@pytest.mark.parametrize(
    ("schema_name", "message", "named"),
    [
        (
            IMAGE,
            SimpleNamespace(
                encoding="bayer_rggb8", height=6, width=8, step=8, data=bytes(48)
            ),
            "bayer_rggb8",
        ),
        (
            COMPRESSED_IMAGE,
            SimpleNamespace(format="gif", data=b"GIF89a" + bytes(16)),
            "gif",
        ),
    ],
)
def test_an_unsupported_encoding_is_named(schema_name, message, named):
    """Verify a frame this decoder cannot read raises an error naming its encoding."""

    with pytest.raises(UnsupportedImageEncoding, match=named):
        decode_rgb(schema_name, message)


@pytest.mark.parametrize("declared", ["jpeg", "bgr8; jpeg compressed bgr8", "PNG"])
def test_a_declared_jpeg_without_its_signature_is_a_corrupt_frame(declared):
    """Verify a frame declared JPEG or PNG whose bytes are neither is corrupt."""

    message = SimpleNamespace(format=declared, data=bytes(64))

    with pytest.raises(ValueError, match="neither JPEG nor PNG") as raised:
        decode_rgb(COMPRESSED_IMAGE, message)
    assert not isinstance(raised.value, UnsupportedImageEncoding)


def test_a_frame_that_fails_in_a_supported_encoding_raises_frame_decode_failed(
    tmp_path,
):
    """Verify only a broken frame in a supported encoding is a frame defect."""

    corrupt = tmp_path / "corrupt.mcap"
    write_image_bag(
        corrupt,
        COMPRESSED_IMAGE,
        [
            {"format": "jpeg", "data": _encoded(_SMOOTH_RGB, ".jpg")},
            {"format": "jpeg", "data": b"\xff\xd8\xff" + bytes(64)},
        ],
        topic=_TOPIC,
    )
    bayer = tmp_path / "bayer.mcap"
    write_image_bag(
        bayer,
        IMAGE,
        [raw_image(numpy.zeros((6, 8, 1), dtype=numpy.uint8), "bayer_rggb8")] * 2,
        topic=_TOPIC,
    )

    def read(path, schema_name):
        payload = BagImagePayload(
            path=UPath(path), topic=_TOPIC, schema_name=schema_name, frame_count=2
        )
        return list(payload.gray_windows([(0, 2)], size=4))

    with pytest.raises(FrameDecodeFailed) as broken:
        read(corrupt, COMPRESSED_IMAGE)
    with pytest.raises(DecodeFailed) as unsupported:
        read(bayer, IMAGE)

    assert _TOPIC in str(broken.value) and "frame 1" in str(broken.value)
    assert not isinstance(unsupported.value, FrameDecodeFailed)


def test_gray_windows_decode_only_the_windows_asked_for(tmp_path):
    """Verify windows come back in order as luma, native frames also at full size."""

    frames = [
        (_RGB.astype(int) + 20 * i).clip(0, 255).astype(numpy.uint8) for i in range(6)
    ]
    path = tmp_path / "camera.mcap"
    write_image_bag(path, IMAGE, [raw_image(f, "rgb8") for f in frames], topic=_TOPIC)
    payload = BagImagePayload(
        path=UPath(path), topic=_TOPIC, schema_name=IMAGE, frame_count=6
    )

    read = list(payload.gray_windows([(1, 3), (4, 9)], size=4, native=frozenset({4})))

    assert [position for position, *_ in read] == [0, 0, 1, 1]
    assert all(small.shape == (4, 4) for _, small, _, _ in read)
    fulls = [full for _, _, full, _ in read]
    assert fulls[0] is None and fulls[3] is None and fulls[2] is not None
    assert numpy.array_equal(fulls[2], cv2.cvtColor(frames[4], cv2.COLOR_RGB2GRAY))
    with pytest.raises(DecodeLimitReached):
        list(payload.gray_windows([(0, 6)], size=4, max_decode_frames=2))


def test_gray_windows_return_large_frames_whole(tmp_path):
    """Verify 1452x1452 frames, over 2 ** 21 pixels, come back whole at native size."""

    frames = [shapes_scene(seed) for seed in range(2)]
    path = tmp_path / "camera.mcap"
    write_image_bag(path, IMAGE, [raw_image(f, "rgb8") for f in frames], topic=_TOPIC)
    payload = BagImagePayload(
        path=UPath(path), topic=_TOPIC, schema_name=IMAGE, frame_count=2
    )

    read = list(payload.gray_windows([(0, 2)], size=4, native=frozenset({0, 1})))

    fulls = [full for _, _, full, _ in read]
    assert [full.shape for full in fulls if full is not None] == [(1452, 1452)] * 2
