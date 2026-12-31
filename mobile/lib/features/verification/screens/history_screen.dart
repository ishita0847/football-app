import 'package:flutter/material.dart';

import '../../../core/di/app_dependencies.dart';
import '../../../core/routing/app_routes.dart';
import '../../../core/widgets/async_state_view.dart';
import '../../../core/widgets/mock_mode_banner.dart';
import '../../../core/widgets/status_badge.dart';
import '../../../domain/models/models.dart';

class HistoryScreen extends StatefulWidget {
  const HistoryScreen({super.key});

  @override
  State<HistoryScreen> createState() => _HistoryScreenState();
}

class _HistoryScreenState extends State<HistoryScreen> {
  bool _loading = true;
  Object? _error;
  List<VerificationRun> _runs = const [];

  @override
  void didChangeDependencies() {
    super.didChangeDependencies();
    if (_loading && _runs.isEmpty && _error == null) {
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
      final page = await deps.verificationService.listVerifications();
      if (mounted) {
        setState(() {
          _runs = page.items;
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
    return Scaffold(
      appBar: AppBar(title: const Text('Verification History')),
      body: Column(
        children: [
          const MockModeBanner(featureUsesLocalMock: true),
          Expanded(
            child: _loading
                ? const AsyncLoadingView(message: 'Loading history…')
                : _error != null
                    ? AsyncErrorView(error: _error!, onRetry: _load)
                    : _runs.isEmpty
                        ? const EmptyStateView(
                            icon: Icons.history,
                            title: 'No verification runs yet',
                          )
                        : RefreshIndicator(
                            onRefresh: _load,
                            child: ListView.separated(
                              padding: const EdgeInsets.all(16),
                              itemCount: _runs.length,
                              separatorBuilder: (_, _) =>
                                  const SizedBox(height: 10),
                              itemBuilder: (context, index) {
                                final run = _runs[index];
                                return Card(
                                  child: ListTile(
                                    title: Text(
                                      '${run.teamName} (${run.ageGroup.label})',
                                      style: const TextStyle(
                                        fontWeight: FontWeight.w600,
                                      ),
                                    ),
                                    subtitle: Column(
                                      crossAxisAlignment:
                                          CrossAxisAlignment.start,
                                      children: [
                                        const SizedBox(height: 4),
                                        RunStatusBadge(status: run.status),
                                        const SizedBox(height: 4),
                                        Text(
                                          '${run.detectedFaceCount} detected · '
                                          '${run.createdAt.toIso8601String().split('T').first}',
                                        ),
                                      ],
                                    ),
                                    trailing: const Icon(Icons.chevron_right),
                                    onTap: () => Navigator.of(context).pushNamed(
                                      AppRoutes.runDetails,
                                      arguments: VerificationRunRouteArgs(
                                        runId: run.id,
                                        initialRun: run,
                                      ),
                                    ),
                                  ),
                                );
                              },
                            ),
                          ),
          ),
        ],
      ),
    );
  }
}
