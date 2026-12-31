import 'package:flutter/material.dart';

import '../../../core/di/app_dependencies.dart';
import '../../../core/routing/app_routes.dart';
import '../../../core/widgets/async_state_view.dart';
import '../../../core/widgets/mock_mode_banner.dart';
import '../../../core/widgets/status_badge.dart';
import '../../../domain/models/models.dart';

/// **Handoff Screen for Shravani (Stage 4.6 — Results & Review).**
///
/// Clearly separates:
/// 1. **AI Suggestions** (outlined badges — `verified_candidate`, `unsure`, `unrecognized`)
/// 2. **Not Detected** roster players (never marked absent automatically)
/// 3. **Referee-Confirmed Attendance** (solid filled badges — `present`, `absent`, `manual`, `face_confirmed`)
class ResultsScreen extends StatefulWidget {
  const ResultsScreen({
    super.key,
    required this.runId,
    this.initialRun,
  });

  final String runId;
  final VerificationRun? initialRun;

  @override
  State<ResultsScreen> createState() => _ResultsScreenState();
}

class _ResultsScreenState extends State<ResultsScreen> {
  bool _loading = true;
  Object? _error;
  VerificationRun? _run;
  List<VerificationFace> _faces = const [];
  List<AttendanceRecord> _attendance = const [];

  @override
  void didChangeDependencies() {
    super.didChangeDependencies();
    if (_loading && _faces.isEmpty && _error == null) {
      _load();
    }
  }

  Future<void> _load() async {
    final deps = AppScope.of(context);
    setState(() {
      _loading = true;
      _error = null;
    });
    try {
      final run = await deps.verificationService.getVerification(widget.runId);
      final facesPage = await deps.verificationService
          .listVerificationFaces(runId: widget.runId);
      final attendancePage = await deps.verificationService
          .getRunAttendance(runId: widget.runId);
      if (mounted) {
        setState(() {
          _run = run;
          _faces = facesPage.items;
          _attendance = attendancePage.items;
          _loading = false;
        });
      }
    } catch (e) {
      if (mounted) {
        setState(() {
          _error = e;
          _loading = false;
        });
      }
    }
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final run = _run ?? widget.initialRun;

    final notDetected = _attendance
        .where((a) => a.detectionStatus == DetectionStatus.notDetected)
        .toList();

    return Scaffold(
      appBar: AppBar(title: const Text('Verification Results')),
      bottomNavigationBar: SafeArea(
        child: Padding(
          padding: const EdgeInsets.all(16),
          child: FilledButton.icon(
            onPressed: run == null
                ? null
                : () => Navigator.of(context).pushNamed(
                      AppRoutes.finalizationSummary,
                      arguments: VerificationRunRouteArgs(
                        runId: run.id,
                        initialRun: run,
                      ),
                    ),
            icon: const Icon(Icons.fact_check_outlined),
            label: const Text('Continue to Finalization'),
          ),
        ),
      ),
      body: Column(
        children: [
          const MockModeBanner(featureUsesLocalMock: true),
          Expanded(
            child: _loading
                ? const AsyncLoadingView(message: 'Loading face results…')
                : _error != null
                    ? AsyncErrorView(error: _error!, onRetry: _load)
                    : ListView(
                        padding: const EdgeInsets.all(16),
                        children: [
                          if (run != null)
                            Card(
                              child: Padding(
                                padding: const EdgeInsets.all(14),
                                child: Column(
                                  crossAxisAlignment: CrossAxisAlignment.start,
                                  children: [
                                    Row(
                                      mainAxisAlignment:
                                          MainAxisAlignment.spaceBetween,
                                      children: [
                                        Text(
                                          '${run.teamName} (${run.ageGroup.label})',
                                          style: theme.textTheme.titleMedium
                                              ?.copyWith(
                                            fontWeight: FontWeight.w600,
                                          ),
                                        ),
                                        RunStatusBadge(status: run.status),
                                      ],
                                    ),
                                    const SizedBox(height: 8),
                                    Text(
                                      'Annotated photo canvas slot for Shravani '
                                      '(boxes use post-EXIF x, y, width, height pixels).',
                                      style: theme.textTheme.bodySmall?.copyWith(
                                        color:
                                            theme.colorScheme.onSurfaceVariant,
                                      ),
                                    ),
                                  ],
                                ),
                              ),
                            ),
                          const SizedBox(height: 16),
                          Text(
                            'AI Face Suggestions (Require Referee Review)',
                            style: theme.textTheme.titleSmall?.copyWith(
                              fontWeight: FontWeight.w700,
                            ),
                          ),
                          const SizedBox(height: 8),
                          for (final face in _faces) ...[
                            Card(
                              child: ListTile(
                                title: Text(
                                  face.suggestedPlayerName ??
                                      'Unmatched Face (${face.faceId})',
                                  style: const TextStyle(
                                    fontWeight: FontWeight.w600,
                                  ),
                                ),
                                subtitle: Column(
                                  crossAxisAlignment: CrossAxisAlignment.start,
                                  children: [
                                    const SizedBox(height: 4),
                                    Wrap(
                                      spacing: 6,
                                      runSpacing: 6,
                                      children: [
                                        AiSuggestionBadge(
                                          status: face.recognitionStatus,
                                        ),
                                        if (face.reviewStatus ==
                                            ReviewStatus.confirmed)
                                          const AttendanceBadge(
                                            status: AttendanceStatus.present,
                                            method:
                                                AttendanceMethod.faceConfirmed,
                                          ),
                                      ],
                                    ),
                                    const SizedBox(height: 4),
                                    Text(
                                      'Box: (${face.box.x}, ${face.box.y}, '
                                      '${face.box.width}×${face.box.height}px)'
                                      '${face.similarityScore != null ? ' · Score: ${face.similarityScore!.toStringAsFixed(2)}' : ''}',
                                      style: theme.textTheme.bodySmall,
                                    ),
                                  ],
                                ),
                                trailing: const Icon(Icons.chevron_right),
                                onTap: () => Navigator.of(context).pushNamed(
                                  AppRoutes.manualReview,
                                  arguments: ManualReviewRouteArgs(
                                    runId: widget.runId,
                                    face: face,
                                  ),
                                ),
                              ),
                            ),
                            const SizedBox(height: 8),
                          ],
                          const SizedBox(height: 12),
                          Text(
                            'Roster Players Not Detected (Not Automatically Absent)',
                            style: theme.textTheme.titleSmall?.copyWith(
                              fontWeight: FontWeight.w700,
                            ),
                          ),
                          const SizedBox(height: 8),
                          if (notDetected.isEmpty)
                            const Text('All roster players were detected.')
                          else
                            for (final record in notDetected) ...[
                              Card(
                                child: ListTile(
                                  title: Text(record.playerName),
                                  subtitle: Wrap(
                                    spacing: 6,
                                    runSpacing: 6,
                                    children: [
                                      Text('CRS ID: ${record.crsId}'),
                                      DetectionBadge(
                                        status: record.detectionStatus,
                                      ),
                                      AttendanceBadge(
                                        status: record.attendanceStatus,
                                        method: record.method,
                                      ),
                                    ],
                                  ),
                                  trailing: const Icon(Icons.chevron_right),
                                  onTap: () => Navigator.of(context).pushNamed(
                                    AppRoutes.manualReview,
                                    arguments: ManualReviewRouteArgs(
                                      runId: widget.runId,
                                      attendanceRecord: record,
                                    ),
                                  ),
                                ),
                              ),
                              const SizedBox(height: 8),
                            ],
                        ],
                      ),
          ),
        ],
      ),
    );
  }
}
