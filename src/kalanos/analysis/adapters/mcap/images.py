"""Decodes image messages from an MCAP file into frames for the vision metrics.

ROS 2's `sensor_msgs` images are read in CDR,
and Foxglove's images in CDR, protobuf and JSON.
A compressed image decodes as JPEG or PNG, told apart by the image bytes.
A raw image decodes for `rgb8`, `bgr8` and `mono8`.
A frame in one of these encodings that fails to decode raises `FrameDecodeFailed`,
so the vision checks can tell it from an encoding they cannot read.
numpy and OpenCV are loaded when a frame is decoded,
so the module imports with `kalanos[mcap]` alone.
"""

# ░█░░░▀█▀░█▀▄░█▀▄░█▀█░█▀▄░▀█▀░█▀▀░█▀▀
# ░█░░░░█░░█▀▄░█▀▄░█▀█░█▀▄░░█░░█▀▀░▀▀█
# ░▀▀▀░▀▀▀░▀▀░░▀░▀░▀░▀░▀░▀░▀▀▀░▀▀▀░▀▀▀

# Built-in
import base64
import json
from collections.abc import Callable, Generator, Iterator, Sequence
from dataclasses import dataclass
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

# External
from upath import UPath

# Internal
from kalanos.analysis.adapters.video import (
    DecodeFailed,
    DecodeLimitReached,
    FrameDecodeFailed,
)
from kalanos.analysis.entry_points import MissingDependency
from kalanos.analysis.optional import load_cv2, load_numpy


if TYPE_CHECKING:
    import numpy as np

# Dependencies added by the mcap adapter
try:
    from mcap.reader import make_reader
    from mcap.records import Schema
    from mcap_protobuf.decoder import DecoderFactory as ProtobufDecoderFactory
    from mcap_ros2.decoder import DecoderFactory
except ImportError as exc:
    raise MissingDependency("kalanos", "mcap") from exc


# ░█▀▀░█▀█░█▀█░█▀▀░▀█▀░█▀█░█▀█░▀█▀░█▀▀
# ░█░░░█░█░█░█░▀▀█░░█░░█▀█░█░█░░█░░▀▀█
# ░▀▀▀░▀▀▀░▀░▀░▀▀▀░░▀░░▀░▀░▀░▀░░▀░░▀▀▀

# The message encodings read, as MCAP names them.
CDR = "cdr"
PROTOBUF = "protobuf"
JSON = "json"

IMAGE = "sensor_msgs/msg/Image"
COMPRESSED_IMAGE = "sensor_msgs/msg/CompressedImage"

# Foxglove's image types: as ROS 2 names them in CDR,
# and as Foxglove's own schemas do in protobuf and JSON.
FOXGLOVE_ROS2_TYPES = frozenset(
    {"foxglove_msgs/msg/RawImage", "foxglove_msgs/msg/CompressedImage"}
)
_FOXGLOVE_TYPES = frozenset({"foxglove.RawImage", "foxglove.CompressedImage"})

# Each message encoding, to the image types read in it.
IMAGE_TYPES: dict[str, frozenset[str]] = {
    CDR: frozenset({IMAGE, COMPRESSED_IMAGE}) | FOXGLOVE_ROS2_TYPES,
    PROTOBUF: _FOXGLOVE_TYPES,
    JSON: _FOXGLOVE_TYPES,
}
_COMPRESSED_TYPES = frozenset(
    {COMPRESSED_IMAGE, "foxglove_msgs/msg/CompressedImage", "foxglove.CompressedImage"}
)

# The raw encodings decoded, with their bytes per pixel.
_RAW_CHANNELS = {"rgb8": 3, "bgr8": 3, "mono8": 1}

# Depth maps, recognised so they stay out of the camera checks.
_DEPTH_ENCODINGS = frozenset({"16UC1", "32FC1"})
_COMPRESSED_DEPTH = "compressedDepth"

# image_transport writes `format` in more than one spelling,
# so a compressed image is identified by its leading bytes instead.
_JPEG_MAGIC = b"\xff\xd8\xff"
_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"

# A PNG's header chunk comes first, so its bit depth and colour type sit at fixed bytes.
# A 16-bit grayscale PNG is read as depth, the usual way to store it in millimetres.
_PNG_DEPTH_AND_COLOUR = slice(24, 26)
_PNG_GRAY_16 = bytes([16, 0])

# A frame whose `format` names one of these was meant to decode as JPEG or PNG.
_DECLARED_DECODABLE = ("jpeg", "jpg", "png")


# ░█▀▀░█░░░█▀█░█▀▀░█▀▀░█▀▀░█▀▀
# ░█░░░█░░░█▀█░▀▀█░▀▀█░█▀▀░▀▀█
# ░▀▀▀░▀▀▀░▀░▀░▀▀▀░▀▀▀░▀▀▀░▀▀▀


class UnsupportedImageEncoding(ValueError):
    """Raised for a message whose encoding or format this module does not decode."""


@dataclass(frozen=True)
class BagImagePayload:
    """The frames of one image topic in an MCAP bag, decoded only when read.

    Each read re-opens the bag and decodes only the messages it asks for,
    so holding the payload costs no memory for the images themselves.

    Attributes
    ----------
    path : UPath
        The bag the topic was read from.
    topic : str
        The image topic.
    schema_name : str
        The topic's message type, one of `IMAGE_TYPES`.
    frame_count : int
        How many messages the topic holds, one frame each.
    """

    path: UPath
    topic: str
    schema_name: str
    frame_count: int

    def __len__(self) -> int:
        """Count the topic's frames without decoding them.

        Returns
        -------
        int
            `frame_count`.
        """

        return self.frame_count

    def fetch(self) -> "list[np.ndarray]":
        """Decode every frame of the topic.

        Returns
        -------
        list of numpy.ndarray
            Each frame as `(height, width, 3)` uint8 RGB, in message order.

        Raises
        ------
        FrameDecodeFailed
            If a frame in an encoding this module decodes fails to decode.
        DecodeFailed
            If the bag cannot be read or a frame's encoding is not supported.
        """

        return [
            self._rgb(index, decoded)
            for index, decoded in self._messages(lambda _: True, self.frame_count)
        ]

    def gray_windows(
        self,
        windows: Sequence[tuple[int, int]],
        size: int,
        native: frozenset[int] = frozenset(),
        max_decode_frames: int | None = None,
    ) -> (
        "Generator[tuple[int, np.ndarray, np.ndarray | None, float | None], None, None]"
    ):
        """Yield each window's position with its frames as `(size, size)` BT.601 luma.

        One forward pass over the topic, decoding only the frames inside a window.
        A window is clipped to the topic's frames.
        The presentation time is always `None`:
        the frame times are the stream's timestamps.

        Parameters
        ----------
        windows : Sequence[tuple[int, int]]
            Ascending, non-overlapping `[start, end)` ranges of the topic's frames.
        size : int
            The side of each yielded square image, in pixels.
        native : frozenset[int]
            The frame indices that also come back at full size.
        max_decode_frames : int | None
            The most frames the read may decode.

        Yields
        ------
        tuple[int, numpy.ndarray, numpy.ndarray | None, None]
            One frame, in window order and frame order within each window:

            - the window's position in `windows`;
            - the frame as a `(size, size)` uint8 luma image;
            - the frame's full-size uint8 luma when its index is in `native`,
              `None` otherwise;
            - `None` for the presentation time.

        Raises
        ------
        RuntimeError
            If numpy or OpenCV is not installed.
        DecodeLimitReached
            If the read would pass `max_decode_frames`.
        FrameDecodeFailed
            If a frame in an encoding this module decodes fails to decode.
        DecodeFailed
            If the bag cannot be read or a frame's encoding is not supported.
        """

        cv2 = load_cv2()
        if load_numpy() is None or cv2 is None:
            raise RuntimeError(
                "gray_windows needs numpy and OpenCV; "
                "install them with pip install 'kalanos[video]'"
            )

        clipped = [
            (position, max(start, 0), min(end, self.frame_count))
            for position, (start, end) in enumerate(windows)
            if max(start, 0) < min(end, self.frame_count)
        ]
        if not clipped:
            return
        position_of = {
            index: position
            for position, start, end in clipped
            for index in range(start, end)
        }

        decoded_count = 0
        for index, decoded in self._messages(position_of.__contains__, clipped[-1][2]):
            if max_decode_frames is not None and decoded_count >= max_decode_frames:
                raise DecodeLimitReached("max_decode_frames reached")
            rgb = self._rgb(index, decoded)
            decoded_count += 1
            luma = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            small = cv2.resize(luma, (size, size), interpolation=cv2.INTER_AREA)
            yield position_of[index], small, luma if index in native else None, None

    def rgb_frame(self, index: int) -> "np.ndarray":
        """Decode one frame at native resolution as RGB, for a preview.

        Parameters
        ----------
        index : int
            The frame's position in the topic.

        Returns
        -------
        numpy.ndarray
            The frame as `(height, width, 3)` uint8 RGB.

        Raises
        ------
        FrameDecodeFailed
            If the frame is in an encoding this module decodes and fails to decode.
        DecodeFailed
            If there is no frame at `index`, the bag cannot be read,
            or the frame's encoding is not supported.
        """

        if 0 <= index < self.frame_count:
            for found, decoded in self._messages(index.__eq__, index + 1):
                return self._rgb(found, decoded)
        raise DecodeFailed(f"{self.topic}: no frame at position {index}")

    def _messages(
        self, keep: Callable[[int], bool], stop: int
    ) -> Iterator[tuple[int, Any]]:
        """Yield the topic's kept messages, decoded, with their index.

        Parameters
        ----------
        keep : Callable[[int], bool]
            Whether the message at an index is decoded and yielded.
        stop : int
            The index at which the read stops.

        Yields
        ------
        tuple[int, Any]
            The message's index in the topic and the decoded message.

        Raises
        ------
        DecodeFailed
            If the bag cannot be opened or a message cannot be read.
        """

        try:
            with self.path.open("rb") as handle:
                reader = make_reader(handle)
                decoders: dict[int, Callable[[bytes], Any]] = {}
                # Index i must be the adapter's i-th timestamp of this topic:
                # both read the topic in file order, with log_time_order=False.
                for index, (schema, channel, message) in enumerate(
                    reader.iter_messages(topics=[self.topic], log_time_order=False)
                ):
                    if index >= stop:
                        return
                    if not keep(index):
                        continue
                    decoder = decoders.get(channel.id)
                    if decoder is None:
                        decoder = _image_decoder(channel.message_encoding, schema)
                        if decoder is None:
                            raise DecodeFailed(
                                f"{self.topic}: no decoder for "
                                f"{channel.message_encoding}"
                            )
                        decoders[channel.id] = decoder
                    yield index, decoder(message.data)
        except DecodeFailed:
            raise
        except Exception as exc:
            raise DecodeFailed(f"{self.path}: {exc}") from exc

    def _rgb(self, index: int, decoded: Any) -> "np.ndarray":
        """Decode one message into an RGB frame, naming the frame if it fails.

        Parameters
        ----------
        index : int
            The message's index in the topic.
        decoded : Any
            The decoded message.

        Returns
        -------
        numpy.ndarray
            The frame as `(height, width, 3)` uint8 RGB.

        Raises
        ------
        FrameDecodeFailed
            If the message is in an encoding this module decodes and fails to decode.
        DecodeFailed
            If the message's encoding is not supported, or decoding fails otherwise.
        """

        try:
            return decode_rgb(self.schema_name, decoded)
        # UnsupportedImageEncoding subclasses ValueError, so it is caught first.
        except UnsupportedImageEncoding as exc:
            raise DecodeFailed(f"{self.topic}: frame {index}: {exc}") from exc
        except ValueError as exc:
            raise FrameDecodeFailed(f"{self.topic}: frame {index}: {exc}") from exc
        except Exception as exc:
            raise DecodeFailed(f"{self.path}: {exc}") from exc


# ░█▄█░█▀▀░▀█▀░█░█░█▀█░█▀▄░█▀▀
# ░█░█░█▀▀░░█░░█▀█░█░█░█░█░▀▀█
# ░▀░▀░▀▀▀░░▀░░▀░▀░▀▀▀░▀▀░░▀▀▀


def json_image(data: bytes) -> SimpleNamespace:
    """Parse a JSON image message into the fields a decoded image message has.

    A field that is missing or of another type gets the empty value of its own type,
    as protobuf gives an unset field.
    Image bytes that are not valid base64, line breaks aside, come back empty,
    so a frame declared as JPEG or PNG reads as a broken frame.

    Parameters
    ----------
    data : bytes
        The message's bytes.

    Returns
    -------
    types.SimpleNamespace
        `format`, `encoding`, `height`, `width`, `step`, and `data` as bytes.

    Raises
    ------
    ValueError
        If the bytes are not valid JSON or hold something other than an object.
    """

    message = json.loads(data)
    if not isinstance(message, dict):
        raise ValueError("message is not a JSON object")

    def field(name: str, empty: Any) -> Any:
        """Read a field, or `empty` when the message holds no value of its type."""

        value = message.get(name)
        # `bool` is an `int` in Python, so the exact type is compared.
        return value if type(value) is type(empty) else empty

    try:
        # Some encoders wrap base64 over lines.
        text = "".join(field("data", "").split())
        pixels = base64.b64decode(text, validate=True)
    except ValueError:
        pixels = b""
    return SimpleNamespace(
        format=field("format", ""),
        encoding=field("encoding", ""),
        height=field("height", 0),
        width=field("width", 0),
        step=field("step", 0),
        data=pixels,
    )


def _image_decoder(
    encoding: str, schema: Schema | None
) -> Callable[[bytes], Any] | None:
    """Build the decoder of one channel's image messages.

    Parameters
    ----------
    encoding : str
        The channel's message encoding.
    schema : Schema or None
        The channel's schema.

    Returns
    -------
    Callable[[bytes], Any] or None
        Turns a message's bytes into a decoded message;
        `None` when the encoding or its schema is not one this module reads.
    """

    if encoding == JSON:
        return json_image
    factory = ProtobufDecoderFactory() if encoding == PROTOBUF else DecoderFactory()
    return factory.decoder_for(encoding, schema)


def is_depth(schema_name: str, decoded: Any) -> bool:
    """Tell whether an image message holds a depth map.

    Parameters
    ----------
    schema_name : str
        The message type, one of `IMAGE_TYPES`.
    decoded : Any
        The decoded message.

    Returns
    -------
    bool
        `True` for a `16UC1` or `32FC1` raw image,
        a compressed image whose format starts with one of those encodings
        or names `compressedDepth`,
        or one whose bytes are a 16-bit grayscale PNG.
    """

    if schema_name not in _COMPRESSED_TYPES:
        return decoded.encoding in _DEPTH_ENCODINGS
    if _COMPRESSED_DEPTH in decoded.format:
        return True
    # image_transport starts `format` with the source image's encoding.
    if decoded.format.partition(";")[0] in _DEPTH_ENCODINGS:
        return True
    header = bytes(decoded.data[: _PNG_DEPTH_AND_COLOUR.stop])
    return (
        header.startswith(_PNG_MAGIC) and header[_PNG_DEPTH_AND_COLOUR] == _PNG_GRAY_16
    )


def decode_rgb(schema_name: str, decoded: Any) -> "np.ndarray":
    """Decode one image message into an RGB frame.

    Parameters
    ----------
    schema_name : str
        The message type, one of `IMAGE_TYPES`.
    decoded : Any
        The decoded message.

    Returns
    -------
    numpy.ndarray
        The frame as a contiguous `(height, width, 3)` uint8 RGB array.

    Raises
    ------
    RuntimeError
        If numpy or OpenCV is not installed.
    UnsupportedImageEncoding
        If the message's encoding or format is not one this module decodes;
        the message names it.
    ValueError
        If the message is in a supported encoding but its frame does not decode.
    """

    numpy = load_numpy()
    cv2 = load_cv2()
    if numpy is None or cv2 is None:
        raise RuntimeError(
            "decoding images needs numpy and OpenCV; "
            "install them with pip install 'kalanos[video]'"
        )

    if schema_name in _COMPRESSED_TYPES:
        data = bytes(decoded.data)
        if data.startswith(_JPEG_MAGIC):
            kind = "JPEG"
        elif data.startswith(_PNG_MAGIC):
            kind = "PNG"
        # Missing magic bytes on a frame declared as JPEG or PNG mean damaged data.
        elif any(word in decoded.format.lower() for word in _DECLARED_DECODABLE):
            raise ValueError(
                f"format {decoded.format!r}: the data is neither JPEG nor PNG"
            )
        else:
            raise UnsupportedImageEncoding(
                f"format {decoded.format!r} is not JPEG or PNG"
            )
        bgr = cv2.imdecode(numpy.frombuffer(data, dtype=numpy.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError(f"{kind} data could not be decoded")
        return numpy.ascontiguousarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))

    encoding = decoded.encoding
    channels = _RAW_CHANNELS.get(encoding)
    if channels is None:
        raise UnsupportedImageEncoding(
            f"encoding {encoding!r} is not supported; rgb8, bgr8 and mono8 are"
        )
    # The encoding is supported from here on, so a bad size is a broken frame.
    height, width, step = decoded.height, decoded.width, decoded.step
    data = bytes(decoded.data)
    if not height or not width:
        raise ValueError(f"encoding {encoding!r}: the image is {width}x{height}")
    if step < width * channels or len(data) < height * step:
        raise ValueError(
            f"encoding {encoding!r}: {len(data)} bytes "
            f"do not hold {height} rows of step {step}"
        )
    pixels = (
        numpy.frombuffer(data, dtype=numpy.uint8)[: height * step]
        .reshape(height, step)[:, : width * channels]
        .reshape(height, width, channels)
    )
    if encoding == "bgr8":
        pixels = pixels[..., ::-1]
    elif encoding == "mono8":
        pixels = numpy.repeat(pixels, 3, axis=2)
    return numpy.ascontiguousarray(pixels)
