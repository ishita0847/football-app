import 'package:flutter/material.dart';

import '../../../core/di/app_dependencies.dart';
import '../../../core/routing/app_routes.dart';
import '../../../core/widgets/async_state_view.dart';
import '../../../core/widgets/mock_mode_banner.dart';
import '../../../core/widgets/status_badge.dart';
import '../../../domain/models/models.dart';

class RunDetailsScreen extends StatefulWidget {
  const RunDetailsScreen({
    super.key,
    required this.runId,
    this.initialRun,
  });

  final String runId;
  final VerificationRun? initialRun;

  @override
  State<RunDetailsScreen> createState() => _RunDetailsScreenState();
}

class _RunDetailsScreenState extends State<RunDetailsScreen> {
  bool _loading = true;
  Object? _error;
  VerificationRun? _run;
  List<AttendanceRecord> _attendance = const [];

  @override
  void didChangeDependencies() {
    super.didChangeDependencies();
    if (_loading && _attendance.isEmpty && _error == null) {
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
      final attendance = await deps.verificationService
          .getRunAttendance(runId: widget.runId);
      if (mounted) {
        setState(() {
          _run = run;
          _attendance = attendance.items;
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
    final run = _run ?? widget.initialRun;

    return Scaffold(
      appBar: AppBar(title: const Text('Run Details')),
      body: Column(
        children: [
          const MockModeBanner(featureUsesLocalMock: true),
          Expanded(
            child: _loading
                ? const AsyncLoadingView(message: 'Loading run details…')
                : _error != null
                    ? AsyncErrorView(error: _error!, onRetry: _load)
                    : ListView(
                        padding: const EdgeInsets.all(16),
                        children: [
                          if (run != null)
                            Card(
                              child: Padding(
                                padding: const EdgeInsets.all(16),
                                child: Column(
                                  crossAxisAlignment: CrossAxisAlignment.start,
                                  children: [
                                    Text(
                                      '${run.teamName} (${run.ageGroup.label})',
                                      style: Theme.of(context)
                                          .textTheme
                                          .titleMedium,
                                    ),
                                    const SizedBox(height: 8),
                                    RunStatusBadge(status: run.status),
                                    const SizedBox(height: 8),
                                    Text('Run ID: ${run.id}'),
                                    Text(
                                      'Models: ${run.detectorName ?? '—'} / ${run.recognizerName ?? '—'}',
                                    ),
                                    const SizedBox(height: 10),
                                    OutlinedButton.icon(
                                      onPressed: () =>
                                          Navigator.of(context).pushNamed(
                                        AppRoutes.results,
                                        arguments: VerificationRunRouteArgs(
                                          runId: run.id,
                                          initialRun: run,
                                        ),
                                      ),
                                      icon: const Icon(Icons.visibility_outlined),
                                      label: const Text('Open Face Results'),
                                    ),
                                  ],
                                ),
                              ),
                            ),
                          const SizedBox(height: 16),
                          Text(
                            'Attendance Snapshot',
                            style: Theme.of(context).textTheme.titleSmall,
                          ),
                          const SizedBox(height: 8),
                          for (final record in _attendance) ...[
                            Card(
                              child: ListTile(
                                title: Text(record.playerName),
                                subtitle: Text('CRS ID: ${record.crsId}'),
                                trailing: AttendanceBadge(
                                  status: record.attendanceStatus,
                                  method: record.method,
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
