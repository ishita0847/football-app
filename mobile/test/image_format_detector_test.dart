import 'dart:typed_data';

import 'package:flutter_test/flutter_test.dart';
import 'package:football_app/features/camera_trial/services/image_format_detector.dart';

/// Builds a minimal JPEG byte sequence with optional APP1 EXIF Orientation
/// and an SOF0 segment describing [width] x [height].
Uint8List _buildMinimalJpeg({
  required int width,
  required int height,
  int? exifOrientation,
  bool littleEndian = true,
  int sofMarker = 0xC0,
}) {
  final builder = BytesBuilder()
    ..add([0xFF, 0xD8]); // SOI

  if (exifOrientation != null) {
    final tiff = BytesBuilder();
    if (littleEndian) {
      tiff.add([
        0x49, 0x49, // II (little-endian)
        0x2A, 0x00, // TIFF magic
        0x08, 0x00, 0x00, 0x00, // IFD0 offset = 8
        0x01, 0x00, // 1 directory entry
        0x12, 0x01, // Tag 0x0112 (Orientation)
        0x03, 0x00, // Type SHORT (3)
        0x01, 0x00, 0x00, 0x00, // Count = 1
        exifOrientation & 0xFF, (exifOrientation >> 8) & 0xFF, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, // Next IFD offset = 0
      ]);
    } else {
      tiff.add([
        0x4D, 0x4D, // MM (big-endian)
        0x00, 0x2A, // TIFF magic
        0x00, 0x00, 0x00, 0x08, // IFD0 offset = 8
        0x00, 0x01, // 1 directory entry
        0x01, 0x12, // Tag 0x0112 (Orientation)
        0x00, 0x03, // Type SHORT (3)
        0x00, 0x00, 0x00, 0x01, // Count = 1
        (exifOrientation >> 8) & 0xFF, exifOrientation & 0xFF, 0x00, 0x00,
        0x00, 0x00, 0x00, 0x00, // Next IFD offset = 0
      ]);
    }

    final exifHeader = [0x45, 0x78, 0x69, 0x66, 0x00, 0x00]; // "Exif\0\0"
    final payloadLength = 2 + exifHeader.length + tiff.length;
    builder
      ..add([0xFF, 0xE1])
      ..add([(payloadLength >> 8) & 0xFF, payloadLength & 0xFF])
      ..add(exifHeader)
      ..add(tiff.takeBytes());
  }

  // SOF segment (length = 11 for 1 component)
  builder
    ..add([0xFF, sofMarker])
    ..add([0x00, 0x0B]) // Segment length
    ..add([0x08]) // Precision
    ..add([(height >> 8) & 0xFF, height & 0xFF])
    ..add([(width >> 8) & 0xFF, width & 0xFF])
    ..add([0x01, 0x01, 0x11, 0x00]) // 1 component
    ..add([0xFF, 0xDA, 0x00, 0x08, 0x01, 0x01, 0x00, 0x00, 0x3F, 0x00]) // SOS
    ..add([0xFF, 0xD9]); // EOI

  return builder.takeBytes();
}

Uint8List _buildFakeHeic(String brand) {
  final brandBytes = brand.codeUnits;
  return Uint8List.fromList([
    0x00, 0x00, 0x00, 0x18, // box size
    0x66, 0x74, 0x79, 0x70, // "ftyp"
    ...brandBytes,
    0x00, 0x00, 0x00, 0x00,
  ]);
}

void main() {
  group('ImageFormatDetector.detectFormat', () {
    test('detects JPEG magic bytes', () {
      final bytes = _buildMinimalJpeg(width: 4000, height: 3000);
      expect(ImageFormatDetector.detectFormat(bytes), ImageFormatDetector.jpeg);
    });

    test('detects HEIC and MIF1 brands', () {
      expect(
        ImageFormatDetector.detectFormat(_buildFakeHeic('heic')),
        ImageFormatDetector.heic,
      );
      expect(
        ImageFormatDetector.detectFormat(_buildFakeHeic('mif1')),
        ImageFormatDetector.heic,
      );
    });

    test('detects PNG magic bytes', () {
      final bytes = Uint8List.fromList([
        0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, 0x00, 0x00,
      ]);
      expect(ImageFormatDetector.detectFormat(bytes), ImageFormatDetector.png);
    });

    test('detects WEBP magic bytes', () {
      final bytes = Uint8List.fromList([
        0x52, 0x49, 0x46, 0x46, 0x00, 0x00, 0x00, 0x00,
        0x57, 0x45, 0x42, 0x50,
      ]);
      expect(ImageFormatDetector.detectFormat(bytes), ImageFormatDetector.webp);
    });

    test('returns UNKNOWN for unrecognized bytes', () {
      expect(
        ImageFormatDetector.detectFormat(Uint8List.fromList([1, 2, 3, 4])),
        ImageFormatDetector.unknown,
      );
    });
  });

  group('ImageFormatDetector.readJpegDimensions', () {
    test('reads width and height from SOF0', () {
      final bytes = _buildMinimalJpeg(width: 4032, height: 3024);
      final dims = ImageFormatDetector.readJpegDimensions(bytes);
      expect(dims, isNotNull);
      expect(dims!.width, 4032);
      expect(dims.height, 3024);
    });

    test('reads width and height from progressive SOF2', () {
      final bytes = _buildMinimalJpeg(
        width: 3840,
        height: 2160,
        sofMarker: 0xC2,
        exifOrientation: 6,
      );
      final dims = ImageFormatDetector.readJpegDimensions(bytes);
      expect(dims, isNotNull);
      expect(dims!.width, 3840);
      expect(dims.height, 2160);
    });

    test('returns null for non-JPEG input', () {
      expect(
        ImageFormatDetector.readJpegDimensions(_buildFakeHeic('heic')),
        isNull,
      );
    });
  });

  group('ImageFormatDetector.readJpegExifOrientation', () {
    test('reads little-endian EXIF orientation', () {
      final bytes = _buildMinimalJpeg(
        width: 4000,
        height: 3000,
        exifOrientation: 6,
        littleEndian: true,
      );
      expect(ImageFormatDetector.readJpegExifOrientation(bytes), 6);
    });

    test('reads big-endian EXIF orientation', () {
      final bytes = _buildMinimalJpeg(
        width: 4000,
        height: 3000,
        exifOrientation: 8,
        littleEndian: false,
      );
      expect(ImageFormatDetector.readJpegExifOrientation(bytes), 8);
    });

    test('returns null when EXIF segment is absent', () {
      final bytes = _buildMinimalJpeg(width: 4000, height: 3000);
      expect(ImageFormatDetector.readJpegExifOrientation(bytes), isNull);
    });
  });
}
