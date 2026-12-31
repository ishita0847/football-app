import 'package:flutter/material.dart';
import 'package:flutter/services.dart';

import '../models/captured_photo_info.dart';

/// Displays key metrics for a captured photograph so teammates can review
/// resolution, output format, orientation normalization, and upload size.
class PhotoMetricsCard extends StatelessWidget {
  const PhotoMetricsCard({
    super.key,
    required this.info,
  });

  final CapturedPhotoInfo info;

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final colorScheme = theme.colorScheme;

    final formatSummary = info.originalFormat == info.format
        ? info.format
        : '${info.originalFormat} → ${info.format}';

    final isUprightJpeg = info.format == 'JPEG';
    final statusColor = isUprightJpeg
        ? colorScheme.primary
        : colorScheme.error;
    final statusLabel = isUprightJpeg
        ? 'Ready as upright JPEG'
        : 'Unexpected format (${info.format})';

    final orientationText = switch (info.exifOrientationBeforeFix) {
      null => info.orientationBaked
          ? 'Normalized (EXIF stripped)'
          : 'Upright (no EXIF tag)',
      1 => info.orientationBaked
          ? 'Normal (1) — EXIF stripped'
          : 'Normal (1)',
      final value => info.orientationBaked
          ? 'Fixed from EXIF $value (baked upright)'
          : 'EXIF $value detected',
    };

    return Card(
      child: Padding(
        padding: const EdgeInsets.all(16),
        child: Column(
          crossAxisAlignment: CrossAxisAlignment.start,
          children: [
            Row(
              children: [
                Icon(
                  isUprightJpeg
                      ? Icons.check_circle_outline
                      : Icons.warning_amber_rounded,
                  color: statusColor,
                  size: 20,
                ),
                const SizedBox(width: 8),
                Expanded(
                  child: Text(
                    statusLabel,
                    style: theme.textTheme.titleSmall?.copyWith(
                      color: statusColor,
                      fontWeight: FontWeight.w600,
                    ),
                  ),
                ),
                TextButton.icon(
                  onPressed: () async {
                    await Clipboard.setData(
                      ClipboardData(text: info.toShareableSummary()),
                    );
                    if (context.mounted) {
                      ScaffoldMessenger.of(context).showSnackBar(
                        const SnackBar(
                          content: Text('Photo metrics copied to clipboard'),
                          behavior: SnackBarBehavior.floating,
                        ),
                      );
                    }
                  },
                  icon: const Icon(Icons.copy, size: 16),
                  label: const Text('Copy'),
                ),
              ],
            ),
            const Divider(height: 20),
            _MetricRow(
              label: 'Width × Height',
              value: '${info.width} × ${info.height} px (${info.megapixelsLabel})',
            ),
            _MetricRow(
              label: 'File format',
              value: formatSummary,
            ),
            _MetricRow(
              label: 'File size',
              value: info.fileSizeMbLabel,
            ),
            _MetricRow(
              label: 'Orientation',
              value: orientationText,
            ),
            if (info.orientationBaked ||
                info.originalFileSizeBytes != info.fileSizeBytes) ...[
              const SizedBox(height: 4),
              _MetricRow(
                label: 'Original size',
                value: info.originalFileSizeMbLabel,
                subtle: true,
              ),
            ],
            if (info.originalWidth != null &&
                info.originalHeight != null &&
                (info.originalWidth != info.width ||
                    info.originalHeight != info.height))
              _MetricRow(
                label: 'Original dims',
                value: '${info.originalWidth} × ${info.originalHeight} px',
                subtle: true,
              ),
            _MetricRow(
              label: 'Camera',
              value: info.cameraLensLabel,
              subtle: true,
            ),
          ],
        ),
      ),
    );
  }
}

class _MetricRow extends StatelessWidget {
  const _MetricRow({
    required this.label,
    required this.value,
    this.subtle = false,
  });

  final String label;
  final String value;
  final bool subtle;

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final textColor = subtle
        ? theme.colorScheme.onSurfaceVariant
        : theme.colorScheme.onSurface;

    return Padding(
      padding: const EdgeInsets.symmetric(vertical: 4),
      child: Row(
        crossAxisAlignment: CrossAxisAlignment.start,
        children: [
          SizedBox(
            width: 120,
            child: Text(
              label,
              style: theme.textTheme.bodyMedium?.copyWith(
                color: theme.colorScheme.onSurfaceVariant,
              ),
            ),
          ),
          Expanded(
            child: Text(
              value,
              textAlign: TextAlign.end,
              style: theme.textTheme.bodyMedium?.copyWith(
                color: textColor,
                fontWeight: subtle ? FontWeight.normal : FontWeight.w600,
              ),
            ),
          ),
        ],
      ),
    );
  }
}
