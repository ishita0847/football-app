import 'dart:convert';
import 'dart:typed_data';

/// Lightweight pure-Dart inspection of image bytes.
///
/// Determines real file format via magic bytes (independent of file extension),
/// extracts JPEG EXIF Orientation (1–8), and reads JPEG SOF dimensions without
/// decoding the full bitmap into memory.
abstract final class ImageFormatDetector {
  static const String jpeg = 'JPEG';
  static const String heic = 'HEIC';
  static const String png = 'PNG';
  static const String webp = 'WEBP';
  static const String unknown = 'UNKNOWN';

  static const Set<String> _heifBrands = {
    'heic',
    'heix',
    'hevc',
    'hevx',
    'mif1',
    'msf1',
    'heif',
  };

  /// Detects image format from the leading file bytes.
  static String detectFormat(Uint8List bytes) {
    if (bytes.length >= 3 &&
        bytes[0] == 0xFF &&
        bytes[1] == 0xD8 &&
        bytes[2] == 0xFF) {
      return jpeg;
    }

    if (bytes.length >= 8 &&
        bytes[0] == 0x89 &&
        bytes[1] == 0x50 &&
        bytes[2] == 0x4E &&
        bytes[3] == 0x47 &&
        bytes[4] == 0x0D &&
        bytes[5] == 0x0A &&
        bytes[6] == 0x1A &&
        bytes[7] == 0x0A) {
      return png;
    }

    if (bytes.length >= 12 &&
        bytes[0] == 0x52 && // R
        bytes[1] == 0x49 && // I
        bytes[2] == 0x46 && // F
        bytes[3] == 0x46 && // F
        bytes[8] == 0x57 && // W
        bytes[9] == 0x45 && // E
        bytes[10] == 0x42 && // B
        bytes[11] == 0x50) {
      return webp;
    }

    // ISO Base Media File Format (HEIC/HEIF): "ftyp" at byte offset 4..8.
    if (bytes.length >= 12 &&
        bytes[4] == 0x66 && // f
        bytes[5] == 0x74 && // t
        bytes[6] == 0x79 && // y
        bytes[7] == 0x70) {
      final brand = ascii.decode(bytes.sublist(8, 12), allowInvalid: true);
      if (_heifBrands.contains(brand.toLowerCase())) {
        return heic;
      }
    }

    return unknown;
  }

  /// Parses the JPEG pixel width and height directly from its SOF marker.
  ///
  /// Returns `null` if [bytes] is not a valid JPEG or has no supported SOF segment.
  static ({int width, int height})? readJpegDimensions(Uint8List bytes) {
    if (detectFormat(bytes) != jpeg) {
      return null;
    }

    var offset = 2; // Skip SOI (FF D8)
    while (offset + 4 <= bytes.length) {
      if (bytes[offset] != 0xFF) {
        return null;
      }

      // Skip fill bytes (0xFF).
      while (offset < bytes.length && bytes[offset] == 0xFF) {
        offset++;
      }
      if (offset >= bytes.length) {
        return null;
      }

      final marker = bytes[offset++];
      // Standalone markers without length field.
      if (marker == 0xD8 || marker == 0xD9 || marker == 0x01 ||
          (marker >= 0xD0 && marker <= 0xD7)) {
        continue;
      }

      // Stop scanning at Start of Scan (image data begins).
      if (marker == 0xDA) {
        return null;
      }

      if (offset + 2 > bytes.length) {
        return null;
      }
      final segmentLength = (bytes[offset] << 8) | bytes[offset + 1];
      if (segmentLength < 2 || offset + segmentLength > bytes.length) {
        return null;
      }

      // SOF0..SOF3, SOF5..SOF7, SOF9..SOF11, SOF13..SOF15.
      final isSof = (marker >= 0xC0 && marker <= 0xC3) ||
          (marker >= 0xC5 && marker <= 0xC7) ||
          (marker >= 0xC9 && marker <= 0xCB) ||
          (marker >= 0xCD && marker <= 0xCF);

      if (isSof && segmentLength >= 7) {
        final height = (bytes[offset + 3] << 8) | bytes[offset + 4];
        final width = (bytes[offset + 5] << 8) | bytes[offset + 6];
        if (width > 0 && height > 0) {
          return (width: width, height: height);
        }
        return null;
      }

      offset += segmentLength;
    }

    return null;
  }

  /// Extracts the EXIF Orientation tag (1–8) from a JPEG APP1 segment.
  ///
  /// Returns `null` if no EXIF Orientation tag is found or bytes are not JPEG.
  static int? readJpegExifOrientation(Uint8List bytes) {
    if (detectFormat(bytes) != jpeg) {
      return null;
    }

    var offset = 2; // Skip SOI
    while (offset + 4 <= bytes.length) {
      if (bytes[offset] != 0xFF) {
        return null;
      }
      while (offset < bytes.length && bytes[offset] == 0xFF) {
        offset++;
      }
      if (offset >= bytes.length) {
        return null;
      }

      final marker = bytes[offset++];
      if (marker == 0xD9 || marker == 0xDA) {
        return null;
      }
      if (marker == 0xD8 || marker == 0x01 || (marker >= 0xD0 && marker <= 0xD7)) {
        continue;
      }

      if (offset + 2 > bytes.length) {
        return null;
      }
      final segmentLength = (bytes[offset] << 8) | bytes[offset + 1];
      if (segmentLength < 2 || offset + segmentLength > bytes.length) {
        return null;
      }

      if (marker == 0xE1 && segmentLength >= 16) {
        final payloadStart = offset + 2;
        final payloadEnd = offset + segmentLength;
        // Check "Exif\0\0" header.
        if (payloadStart + 6 <= payloadEnd &&
            bytes[payloadStart] == 0x45 &&
            bytes[payloadStart + 1] == 0x78 &&
            bytes[payloadStart + 2] == 0x69 &&
            bytes[payloadStart + 3] == 0x66 &&
            bytes[payloadStart + 4] == 0x00 &&
            bytes[payloadStart + 5] == 0x00) {
          final tiffStart = payloadStart + 6;
          return _parseTiffOrientation(bytes, tiffStart, payloadEnd);
        }
      }

      offset += segmentLength;
    }

    return null;
  }

  static int? _parseTiffOrientation(Uint8List bytes, int tiffStart, int end) {
    if (tiffStart + 8 > end) {
      return null;
    }

    final byte0 = bytes[tiffStart];
    final byte1 = bytes[tiffStart + 1];
    final bool isLittleEndian;
    if (byte0 == 0x49 && byte1 == 0x49) {
      isLittleEndian = true; // II
    } else if (byte0 == 0x4D && byte1 == 0x4D) {
      isLittleEndian = false; // MM
    } else {
      return null;
    }

    int readUint16(int pos) {
      if (isLittleEndian) {
        return bytes[pos] | (bytes[pos + 1] << 8);
      }
      return (bytes[pos] << 8) | bytes[pos + 1];
    }

    int readUint32(int pos) {
      if (isLittleEndian) {
        return bytes[pos] |
            (bytes[pos + 1] << 8) |
            (bytes[pos + 2] << 16) |
            (bytes[pos + 3] << 24);
      }
      return (bytes[pos] << 24) |
          (bytes[pos + 1] << 16) |
          (bytes[pos + 2] << 8) |
          bytes[pos + 3];
    }

    // Verify TIFF magic number 0x002A.
    if (readUint16(tiffStart + 2) != 0x002A) {
      return null;
    }

    final ifdOffset = readUint32(tiffStart + 4);
    final ifdStart = tiffStart + ifdOffset;
    if (ifdStart + 2 > end) {
      return null;
    }

    final entryCount = readUint16(ifdStart);
    for (var i = 0; i < entryCount; i++) {
      final entryPos = ifdStart + 2 + (i * 12);
      if (entryPos + 12 > end) {
        return null;
      }
      final tag = readUint16(entryPos);
      if (tag == 0x0112) {
        // Orientation tag (SHORT, count 1)
        final orientation = readUint16(entryPos + 8);
        if (orientation >= 1 && orientation <= 8) {
          return orientation;
        }
        return null;
      }
    }

    return null;
  }
}
