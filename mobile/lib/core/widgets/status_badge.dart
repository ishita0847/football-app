import 'package:flutter/material.dart';

import '../../domain/enums/app_enums.dart';
import '../theme/app_theme.dart';

/// Outlined badge strictly for **AI suggestions** (NEVER confirmed attendance).
class AiSuggestionBadge extends StatelessWidget {
  const AiSuggestionBadge({
    super.key,
    required this.status,
    this.compact = false,
  });

  final RecognitionStatus status;
  final bool compact;

  @override
  Widget build(BuildContext context) {
    final colors = context.statusColors;
    final (fg, bg, icon, text) = switch (status) {
      RecognitionStatus.verifiedCandidate => (
          colors.aiSuggested,
          colors.aiSuggestedBg,
          Icons.auto_awesome_outlined,
          compact ? 'AI Match?' : 'AI Suggested (Unconfirmed)',
        ),
      RecognitionStatus.unsure => (
          colors.aiUnsure,
          colors.aiUnsureBg,
          Icons.help_outline,
          compact ? 'AI Unsure' : 'AI Unsure — Check',
        ),
      RecognitionStatus.unrecognized => (
          colors.aiUnrecognized,
          colors.aiUnrecognizedBg,
          Icons.person_search_outlined,
          compact ? 'Unrecognized' : 'AI Unrecognized',
        ),
    };

    return _PillBadge(
      label: text,
      icon: icon,
      foreground: fg,
      background: bg,
      outlined: true,
    );
  }
}

/// Solid filled badge strictly for **referee-confirmed attendance**.
class AttendanceBadge extends StatelessWidget {
  const AttendanceBadge({
    super.key,
    required this.status,
    this.method,
  });

  final AttendanceStatus status;
  final AttendanceMethod? method;

  @override
  Widget build(BuildContext context) {
    final colors = context.statusColors;
    final scheme = Theme.of(context).colorScheme;

    final (fg, bg, icon, outlined, label) = switch (status) {
      AttendanceStatus.present => (
          method == AttendanceMethod.manual
              ? colors.manualVerifiedFg
              : colors.confirmedPresentFg,
          method == AttendanceMethod.manual
              ? colors.manualVerified
              : colors.confirmedPresent,
          method == AttendanceMethod.manual
              ? Icons.fact_check
              : Icons.check_circle,
          false,
          method == null ? 'Present' : 'Present · ${method!.label}',
        ),
      AttendanceStatus.absent => (
          colors.confirmedAbsentFg,
          colors.confirmedAbsent,
          Icons.cancel,
          false,
          'Absent (Confirmed)',
        ),
      AttendanceStatus.undecided => (
          scheme.onSurfaceVariant,
          scheme.surfaceContainerHighest,
          Icons.hourglass_empty,
          true,
          'Undecided',
        ),
    };

    return _PillBadge(
      label: label,
      icon: icon,
      foreground: fg,
      background: bg,
      outlined: outlined,
    );
  }
}

/// Badge for detection status (`not_detected` NEVER means absent).
class DetectionBadge extends StatelessWidget {
  const DetectionBadge({super.key, required this.status});

  final DetectionStatus status;

  @override
  Widget build(BuildContext context) {
    final colors = context.statusColors;
    final isNotDetected = status == DetectionStatus.notDetected;
    return _PillBadge(
      label: isNotDetected ? 'Not Detected (Check)' : 'Detected',
      icon: isNotDetected ? Icons.visibility_off_outlined : Icons.visibility_outlined,
      foreground: isNotDetected ? colors.notDetected : colors.aiSuggested,
      background: isNotDetected ? colors.notDetectedBg : colors.aiSuggestedBg,
      outlined: true,
    );
  }
}

class RunStatusBadge extends StatelessWidget {
  const RunStatusBadge({super.key, required this.status});

  final RunStatus status;

  @override
  Widget build(BuildContext context) {
    final colors = context.statusColors;
    final scheme = Theme.of(context).colorScheme;
    final (fg, bg, icon, outlined) = switch (status) {
      RunStatus.processing => (
          colors.aiSuggested,
          colors.aiSuggestedBg,
          Icons.sync,
          true,
        ),
      RunStatus.reviewRequired => (
          colors.aiUnsure,
          colors.aiUnsureBg,
          Icons.rate_review_outlined,
          true,
        ),
      RunStatus.finalized => (
          colors.confirmedPresentFg,
          colors.confirmedPresent,
          Icons.verified,
          false,
        ),
      RunStatus.failed => (
          scheme.onError,
          scheme.error,
          Icons.error_outline,
          false,
        ),
    };

    return _PillBadge(
      label: status.label,
      icon: icon,
      foreground: fg,
      background: bg,
      outlined: outlined,
    );
  }
}

class AgeGroupBadge extends StatelessWidget {
  const AgeGroupBadge({super.key, required this.ageGroup});

  final AgeGroup ageGroup;

  @override
  Widget build(BuildContext context) {
    final scheme = Theme.of(context).colorScheme;
    return _PillBadge(
      label: ageGroup.apiValue,
      foreground: scheme.onSecondaryContainer,
      background: scheme.secondaryContainer,
      outlined: false,
    );
  }
}

class _PillBadge extends StatelessWidget {
  const _PillBadge({
    required this.label,
    required this.foreground,
    required this.background,
    required this.outlined,
    this.icon,
  });

  final String label;
  final Color foreground;
  final Color background;
  final bool outlined;
  final IconData? icon;

  @override
  Widget build(BuildContext context) {
    return Container(
      padding: const EdgeInsets.symmetric(horizontal: 10, vertical: 5),
      decoration: BoxDecoration(
        color: background,
        borderRadius: BorderRadius.circular(999),
        border: outlined ? Border.all(color: foreground, width: 1.2) : null,
      ),
      child: Row(
        mainAxisSize: MainAxisSize.min,
        children: [
          if (icon != null) ...[
            Icon(icon, size: 14, color: foreground),
            const SizedBox(width: 5),
          ],
          Flexible(
            child: Text(
              label,
              overflow: TextOverflow.ellipsis,
              style: Theme.of(context).textTheme.labelSmall?.copyWith(
                    color: foreground,
                    fontWeight: FontWeight.w600,
                  ),
            ),
          ),
        ],
      ),
    );
  }
}
