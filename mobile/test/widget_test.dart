import 'package:flutter/material.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:football_app/features/camera_trial/models/captured_photo_info.dart';
import 'package:football_app/features/camera_trial/widgets/photo_metrics_card.dart';

void main() {
  testWidgets('PhotoMetricsCard displays resolution, format conversion, and MB size', (
    tester,
  ) async {
    final info = CapturedPhotoInfo(
      filePath: '/tmp/secret_path_should_not_appear.jpg',
      width: 3024,
      height: 4032,
      format: 'JPEG',
      fileSizeBytes: 3 * 1024 * 1024,
      originalFormat: 'HEIC',
      originalFileSizeBytes: 2 * 1024 * 1024,
      originalWidth: 4032,
      originalHeight: 3024,
      exifOrientationBeforeFix: 6,
      orientationBaked: true,
      cameraLensLabel: 'Rear',
      capturedAt: DateTime(2026, 12, 29, 15, 30),
    );

    await tester.pumpWidget(
      MaterialApp(
        home: Scaffold(
          body: SingleChildScrollView(
            child: PhotoMetricsCard(info: info),
          ),
        ),
      ),
    );

    expect(find.text('Ready as upright JPEG'), findsOneWidget);
    expect(find.text('3024 × 4032 px (12.2 MP)'), findsOneWidget);
    expect(find.text('HEIC → JPEG'), findsOneWidget);
    expect(find.text('3.00 MB'), findsOneWidget);
    expect(find.text('Fixed from EXIF 6 (baked upright)'), findsOneWidget);
    expect(find.text('2.00 MB'), findsOneWidget);

    // Ensure shareable summary never includes the local file path.
    final summary = info.toShareableSummary();
    expect(summary, isNot(contains('secret_path_should_not_appear')));
    expect(summary, contains('3024 × 4032 px'));
    expect(summary, contains('3.00 MB'));
    expect(summary, contains('Original format: HEIC'));
  });
}
