import 'dart:async';

import 'package:flutter/material.dart';

import '../../../core/di/app_dependencies.dart';
import '../../../core/routing/app_routes.dart';
import '../../../core/widgets/async_state_view.dart';
import '../../../core/widgets/mock_mode_banner.dart';
import '../../../core/widgets/status_badge.dart';
import '../../../domain/models/models.dart';

/// Polls `GET /verifications/{id}` every 3 seconds until status leaves
/// `processing`, then navigates to [AppRoutes.results] (or shows retry on fail).
class ProcessingStateScreen extends StatefulWidget {
  const ProcessingStateScreen({
    super.key,
    required this.runId,
    this.initialRun,
  });

  final String runId;
  final VerificationRun? initialRun;

  @override
  State<ProcessingStateScreen> createState() => _ProcessingStateScreenState();
}

class _ProcessingStateScreenState extends State<ProcessingStateScreen> {
  Timer? _pollTimer;
  VerificationRun? _run;
  Object? _error;
  bool _isPolling = false;
  int _pollCount = 0;

  @override
  void initState() {
    super.initState();
    _run = widget.initialRun;
  }

  @override
  void didChangeDependencies() {
    super.didChangeDependencies();
    if (_pollTimer == null && _error == null) {
      _startPolling();
    }
  }

  @override
  void dispose() {
    _pollTimer?.cancel();
    super.dispose();
  }

  void _startPolling() {
    _pollTimer?.cancel();
    final interval = AppScope.of(context).config.pollInterval;
    _pollOnce();
    _pollTimer = Timer.periodic(interval, (_) => _pollOnce());
  }

  Future<void> _pollOnce() async {
    if (_isPolling || !mounted) return;
    _isPolling = true;
    final deps = AppScope.of(context);
    try {
      final run = await deps.verificationService.getVerification(widget.runId);
      if (!mounted) return;
      setState(() {
        _run = run;
        _error = null;
        _pollCount++;
      });

      if (run.status == RunStatus.reviewRequired ||
          run.status == RunStatus.finalized) {
        _pollTimer?.cancel();
        Navigator.of(context).pushReplacementNamed(
          AppRoutes.results,
          arguments: VerificationRunRouteArgs(runId: run.id, initialRun: run),
        );
      } else if (run.status == RunStatus.failed) {
        _pollTimer?.cancel();
      }
    } catch (e) {
      if (mounted) {
        _pollTimer?.cancel();
        setState(() => _error = e);
      }
    } finally {
      _isPolling = false;
    }
  }

  @override
  Widget build(BuildContext context) {
    final run = _run;
    final theme = Theme.of(context);

    return Scaffold(
      appBar: AppBar(title: const Text('Processing Verification')),
      body: Column(
        children: [
          const MockModeBanner(featureUsesLocalMock: true),
          Expanded(
            child: _error != null
                ? AsyncErrorView(
                    error: _error!,
                    onRetry: () {
                      setState(() => _error = null);
                      _startPolling();
                    },
                  )
                : run?.status == RunStatus.failed
                    ? Center(
                        child: Padding(
                          padding: const EdgeInsets.all(24),
                          child: Column(
                            mainAxisSize: MainAxisSize.min,
                            children: [
                              Icon(
                                Icons.error_outline,
                                size: 56,
                                color: theme.colorScheme.error,
                              ),
                              const SizedBox(height: 12),
                              Text(
                                run!.failureReason ??
                                    'Verification processing failed.',
                                textAlign: TextAlign.center,
                                style: theme.textTheme.bodyLarge,
                              ),
                              const SizedBox(height: 20),
                              FilledButton.icon(
                                onPressed: () => Navigator.of(context)
                                    .pushReplacementNamed(
                                  AppRoutes.groupCapture,
                                ),
                                icon: const Icon(Icons.replay),
                                label: const Text('Start New Capture'),
                              ),
                            ],
                          ),
                        ),
                      )
                    : Center(
                        child: Padding(
                          padding: const EdgeInsets.all(24),
                          child: Column(
                            mainAxisSize: MainAxisSize.min,
                            children: [
                              const CircularProgressIndicator(),
                              const SizedBox(height: 20),
                              if (run != null) RunStatusBadge(status: run.status),
                              const SizedBox(height: 12),
                              Text(
                                'Detecting and matching faces…',
                                style: theme.textTheme.titleMedium,
                              ),
                              const SizedBox(height: 6),
                              Text(
                                'Checking status every 3 seconds (check #$_pollCount)',
                                style: theme.textTheme.bodySmall?.copyWith(
                                  color: theme.colorScheme.onSurfaceVariant,
                                ),
                              ),
                            ],
                          ),
                        ),
                      ),
          ),
        ],
      ),
    );
  }
}
