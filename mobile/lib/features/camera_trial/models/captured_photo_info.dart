import 'package:flutter/foundation.dart';

/// Metadata for a captured and normalized photograph.
///
/// Never include raw image bytes or sensitive identifiers in logs or [toString].
@immutable
class CapturedPhotoInfo {
  const CapturedPhotoInfo({
    required this.filePath,
    required this.width,
    required this.height,
    required this.format,
    required this.fileSizeBytes,
    required this.originalFormat,
    required this.originalFileSizeBytes,
    required this.exifOrientationBeforeFix,
    required this.orientationBaked,
    required this.cameraLensLabel,
    required this.capturedAt,
    this.originalWidth,
    this.originalHeight,
  });

  final String filePath;
  final int width;
  final int height;

  /// Final file format detected from magic bytes (e.g. `JPEG`).
  final String format;

  final int fileSizeBytes;

  /// Original format detected from the raw camera output (e.g. `JPEG`, `HEIC`).
  final String originalFormat;

  final int originalFileSizeBytes;

  /// Optional raw source dimensions before normalization.
  final int? originalWidth;
  final int? originalHeight;

  /// EXIF Orientation tag (1–8) from the raw capture, or `null` if absent.
  final int? exifOrientationBeforeFix;

  /// Whether pixel orientation was baked upright and EXIF stripped.
  final bool orientationBaked;

  /// Human-readable camera label (e.g. `Rear`, `Front`).
  final String cameraLensLabel;

  final DateTime capturedAt;

  double get fileSizeMb => fileSizeBytes / (1024 * 1024);

  double get originalFileSizeMb => originalFileSizeBytes / (1024 * 1024);

  String get fileSizeMbLabel => '${fileSizeMb.toStringAsFixed(2)} MB';

  String get originalFileSizeMbLabel =>
      '${originalFileSizeMb.toStringAsFixed(2)} MB';

  String get resolutionLabel => '$width × $height px';

  String get megapixelsLabel {
    final mp = (width * height) / 1000000;
    return '${mp.toStringAsFixed(1)} MP';
  }

  /// Plain-text summary safe to share with teammates (no file path or image data).
  String toShareableSummary() {
    final buffer = StringBuffer()
      ..writeln('Camera Trial Capture')
      ..writeln('Camera: $cameraLensLabel')
      ..writeln('Resolution: $resolutionLabel ($megapixelsLabel)')
      ..writeln('Format: $format')
      ..writeln('File size: $fileSizeMbLabel ($fileSizeBytes bytes)')
      ..writeln('Original format: $originalFormat')
      ..writeln(
        'Original size: $originalFileSizeMbLabel ($originalFileSizeBytes bytes)',
      );

    if (originalWidth != null && originalHeight != null) {
      buffer.writeln('Original resolution: $originalWidth × $originalHeight px');
    }

    if (exifOrientationBeforeFix != null) {
      buffer.writeln('Source EXIF orientation: $exifOrientationBeforeFix');
    } else {
      buffer.writeln('Source EXIF orientation: none');
    }

    buffer.writeln(
      'Orientation normalized: ${orientationBaked ? 'Yes (baked upright, EXIF stripped)' : 'No (already upright JPEG)'}',
    );

    return buffer.toString().trimRight();
  }

  @override
  String toString() =>
      'CapturedPhotoInfo($width×$height, $format, $fileSizeMbLabel)';
}
