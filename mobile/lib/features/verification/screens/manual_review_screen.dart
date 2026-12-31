import 'package:flutter/material.dart';

import '../../../core/di/app_dependencies.dart';
import '../../../core/widgets/mock_mode_banner.dart';
import '../../../core/widgets/status_badge.dart';
import '../../../domain/models/models.dart';

/// Skeleton screen for manual identity review & attendance overrides.
class ManualReviewScreen extends StatefulWidget {
  const ManualReviewScreen({
    super.key,
    required this.runId,
    this.face,
    this.attendanceRecord,
  });

  final String runId;
  final VerificationFace? face;
  final AttendanceRecord? attendanceRecord;

  @override
  State<ManualReviewScreen> createState() => _ManualReviewScreenState();
}

class _ManualReviewScreenState extends State<ManualReviewScreen> {
  final _reasonController = TextEditingController();
  bool _saving = false;
  String? _statusMessage;

  @override
  void dispose() {
    _reasonController.dispose();
    super.dispose();
  }

  Future<void> _confirmFace() async {
    final face = widget.face;
    if (face == null) return;
    final deps = AppScope.of(context);
    setState(() => _saving = true);
    try {
      await deps.verificationService.reviewFace(
        runId: widget.runId,
        faceId: face.faceId,
        reviewStatus: ReviewStatus.confirmed,
        playerId: face.suggestedPlayerId,
        reason: _reasonController.text.trim(),
      );
      if (mounted) {
        setState(() {
          _saving = false;
          _statusMessage = 'Confirmed as face_confirmed (mock).';
        });
      }
    } finally {
      if (mounted) setState(() => _saving = false);
    }
  }

  Future<void> _markAttendance(AttendanceStatus status) async {
    final record = widget.attendanceRecord;
    if (record == null) return;
    final deps = AppScope.of(context);
    setState(() => _saving = true);
    try {
      await deps.verificationService.updateAttendance(
        runId: widget.runId,
        playerId: record.playerId,
        status: status,
        method: AttendanceMethod.manual,
        reason: _reasonController.text.trim(),
      );
      if (mounted) {
        setState(() {
          _saving = false;
          _statusMessage =
              'Saved ${status.apiValue} via manual check (mock).';
        });
      }
    } finally {
      if (mounted) setState(() => _saving = false);
    }
  }

  @override
  Widget build(BuildContext context) {
    final face = widget.face;
    final record = widget.attendanceRecord;

    return Scaffold(
      appBar: AppBar(title: const Text('Manual Review')),
      body: Column(
        children: [
          const MockModeBanner(featureUsesLocalMock: true),
          Expanded(
            child: ListView(
              padding: const EdgeInsets.all(16),
              children: [
                if (face != null) ...[
                  Card(
                    child: Padding(
                      padding: const EdgeInsets.all(14),
                      child: Column(
                        crossAxisAlignment: CrossAxisAlignment.start,
                        children: [
                          Text(
                            face.suggestedPlayerName ??
                                'Unrecognized Face (${face.faceId})',
                            style: Theme.of(context).textTheme.titleMedium,
                          ),
                          const SizedBox(height: 8),
                          AiSuggestionBadge(status: face.recognitionStatus),
                        ],
                      ),
                    ),
                  ),
                ],
                if (record != null) ...[
                  Card(
                    child: Padding(
                      padding: const EdgeInsets.all(14),
                      child: Column(
                        crossAxisAlignment: CrossAxisAlignment.start,
                        children: [
                          Text(
                            record.playerName,
                            style: Theme.of(context).textTheme.titleMedium,
                          ),
                          Text('CRS ID: ${record.crsId}'),
                          const SizedBox(height: 8),
                          Wrap(
                            spacing: 6,
                            children: [
                              DetectionBadge(status: record.detectionStatus),
                              AttendanceBadge(
                                status: record.attendanceStatus,
                                method: record.method,
                              ),
                            ],
                          ),
                        ],
                      ),
                    ),
                  ),
                ],
                const SizedBox(height: 16),
                TextField(
                  controller: _reasonController,
                  maxLines: 2,
                  decoration: const InputDecoration(
                    labelText: 'Reason / verification note',
                  ),
                ),
                const SizedBox(height: 16),
                if (face != null)
                  FilledButton.icon(
                    onPressed: _saving ? null : _confirmFace,
                    icon: const Icon(Icons.check_circle_outline),
                    label: const Text('Confirm Suggested Identity'),
                  ),
                if (record != null) ...[
                  FilledButton.icon(
                    onPressed: _saving
                        ? null
                        : () => _markAttendance(AttendanceStatus.present),
                    icon: const Icon(Icons.fact_check_outlined),
                    label: const Text('Mark Present (Manual Check)'),
                  ),
                  const SizedBox(height: 10),
                  OutlinedButton.icon(
                    onPressed: _saving
                        ? null
                        : () => _markAttendance(AttendanceStatus.absent),
                    icon: const Icon(Icons.cancel_outlined),
                    label: const Text('Mark Absent After Checking'),
                  ),
                ],
                if (_statusMessage != null) ...[
                  const SizedBox(height: 14),
                  Text(
                    _statusMessage!,
                    textAlign: TextAlign.center,
                    style: const TextStyle(fontWeight: FontWeight.w600),
                  ),
                ],
              ],
            ),
          ),
        ],
      ),
    );
  }
}
