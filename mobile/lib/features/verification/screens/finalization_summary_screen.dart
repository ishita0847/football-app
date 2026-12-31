import 'package:flutter/material.dart';

import '../../../core/di/app_dependencies.dart';
import '../../../core/routing/app_routes.dart';
import '../../../core/widgets/mock_mode_banner.dart';
import '../../../core/widgets/status_badge.dart';
import '../../../domain/models/models.dart';

class FinalizationSummaryScreen extends StatefulWidget {
  const FinalizationSummaryScreen({
    super.key,
    required this.runId,
    this.initialRun,
  });

  final String runId;
  final VerificationRun? initialRun;

  @override
  State<FinalizationSummaryScreen> createState() =>
      _FinalizationSummaryScreenState();
}

class _FinalizationSummaryScreenState extends State<FinalizationSummaryScreen> {
  bool _submitting = false;
  VerificationRun? _run;
  String? _idempotencyKey;

  @override
  void initState() {
    super.initState();
    _run = widget.initialRun;
  }

  Future<void> _finalize() async {
    final deps = AppScope.of(context);
    _idempotencyKey ??= deps.idempotencyKeys.nextKey();
    setState(() => _submitting = true);
    try {
      final finalized = await deps.verificationService.finalizeRun(
        runId: widget.runId,
        idempotencyKey: _idempotencyKey,
      );
      if (mounted) {
        setState(() {
          _run = finalized;
          _submitting = false;
        });
      }
    } finally {
      if (mounted) setState(() => _submitting = false);
    }
  }

  @override
  Widget build(BuildContext context) {
    final run = _run;
    final isFinalized = run?.status == RunStatus.finalized;

    return Scaffold(
      appBar: AppBar(title: const Text('Finalization Summary')),
      body: Column(
        children: [
          const MockModeBanner(featureUsesLocalMock: true),
          Expanded(
            child: Padding(
              padding: const EdgeInsets.all(16),
              child: Column(
                crossAxisAlignment: CrossAxisAlignment.stretch,
                children: [
                  Card(
                    child: Padding(
                      padding: const EdgeInsets.all(16),
                      child: Column(
                        crossAxisAlignment: CrossAxisAlignment.start,
                        children: [
                          if (run != null) ...[
                            Text(
                              '${run.teamName} (${run.ageGroup.label})',
                              style: Theme.of(context).textTheme.titleMedium,
                            ),
                            const SizedBox(height: 8),
                            RunStatusBadge(status: run.status),
                            const SizedBox(height: 12),
                            Text('Detected faces: ${run.detectedFaceCount}'),
                            Text('Unresolved cases: ${run.unresolvedCount}'),
                          ] else
                            Text('Run ID: ${widget.runId}'),
                        ],
                      ),
                    ),
                  ),
                  const SizedBox(height: 16),
                  if (isFinalized)
                    FilledButton.icon(
                      onPressed: () => Navigator.of(context)
                          .pushNamedAndRemoveUntil(
                        AppRoutes.history,
                        ModalRoute.withName(AppRoutes.home),
                      ),
                      icon: const Icon(Icons.history),
                      label: const Text('View History'),
                    )
                  else
                    FilledButton.icon(
                      onPressed: _submitting ? null : _finalize,
                      icon: const Icon(Icons.verified_outlined),
                      label: Text(
                        _submitting ? 'Finalizing…' : 'Finalize Attendance',
                      ),
                    ),
                ],
              ),
            ),
          ),
        ],
      ),
    );
  }
}
