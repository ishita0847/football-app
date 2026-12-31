import 'package:flutter/material.dart';

import '../../../core/di/app_dependencies.dart';
import '../../../core/routing/app_routes.dart';
import '../../../core/widgets/async_state_view.dart';
import '../../../core/widgets/mock_mode_banner.dart';
import '../../../core/widgets/team_progress_bar.dart';
import '../../../domain/models/models.dart';

/// Team picker + group photo capture skeleton (in-app only, NO gallery upload).
///
/// Generates one UUID v4 `Idempotency-Key` per verification submission and
/// reuses it on retry; tapping "Retake / New Run" starts a fresh key.
class TeamPickerCameraScreen extends StatefulWidget {
  const TeamPickerCameraScreen({super.key});

  @override
  State<TeamPickerCameraScreen> createState() => _TeamPickerCameraScreenState();
}

class _TeamPickerCameraScreenState extends State<TeamPickerCameraScreen> {
  bool _loading = true;
  bool _submitting = false;
  Object? _error;
  List<Team> _teams = const [];
  Team? _selectedTeam;
  String? _runIdempotencyKey;

  @override
  void didChangeDependencies() {
    super.didChangeDependencies();
    if (_loading && _teams.isEmpty && _error == null) {
      _loadTeams();
    }
  }

  Future<void> _loadTeams() async {
    final deps = AppScope.of(context);
    setState(() {
      _loading = true;
      _error = null;
    });
    try {
      final page = await deps.adminService.listTeams();
      if (mounted) {
        setState(() {
          _teams = page.items;
          _selectedTeam = page.items.isNotEmpty ? page.items.first : null;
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

  Future<void> _submitMockRun() async {
    final team = _selectedTeam;
    if (team == null || _submitting) return;
    final deps = AppScope.of(context);
    _runIdempotencyKey ??= deps.idempotencyKeys.nextKey();

    setState(() => _submitting = true);
    try {
      final run = await deps.verificationService.createVerificationRun(
        teamId: team.id,
        jpegFilePaths: const [],
        idempotencyKey: _runIdempotencyKey,
      );
      if (mounted) {
        Navigator.of(context).pushReplacementNamed(
          AppRoutes.processing,
          arguments: VerificationRunRouteArgs(runId: run.id, initialRun: run),
        );
      }
    } catch (e) {
      if (mounted) {
        setState(() {
          _error = e;
          _submitting = false;
        });
      }
    }
  }

  @override
  Widget build(BuildContext context) {
    return Scaffold(
      appBar: AppBar(title: const Text('Group Photo Capture')),
      body: Column(
        children: [
          const MockModeBanner(featureUsesLocalMock: true),
          Expanded(
            child: _loading
                ? const AsyncLoadingView(message: 'Loading assigned teams…')
                : _error != null
                    ? AsyncErrorView(error: _error!, onRetry: _loadTeams)
                    : ListView(
                        padding: const EdgeInsets.all(16),
                        children: [
                          Text(
                            '1. Select team',
                            style: Theme.of(context).textTheme.titleSmall,
                          ),
                          const SizedBox(height: 8),
                          RadioGroup<String>(
                            groupValue: _selectedTeam?.id,
                            onChanged: (selectedId) {
                              if (selectedId == null) return;
                              final team = _teams.firstWhere(
                                (t) => t.id == selectedId,
                              );
                              setState(() {
                                _selectedTeam = team;
                                _runIdempotencyKey = null;
                              });
                            },
                            child: Column(
                              children: [
                                for (final team in _teams) ...[
                                  TeamSummaryCard(
                                    team: team,
                                    trailing: Radio<String>(value: team.id),
                                    onTap: () => setState(() {
                                      _selectedTeam = team;
                                      _runIdempotencyKey = null;
                                    }),
                                  ),
                                  const SizedBox(height: 8),
                                ],
                              ],
                            ),
                          ),
                          const SizedBox(height: 12),
                          Text(
                            '2. Capture group photo (in-app JPEG only — no gallery upload)',
                            style: Theme.of(context).textTheme.titleSmall,
                          ),
                          const SizedBox(height: 10),
                          OutlinedButton.icon(
                            onPressed: () => Navigator.of(context)
                                .pushNamed(AppRoutes.cameraTrial),
                            icon: const Icon(Icons.camera_alt_outlined),
                            label: const Text('Open Stage 1 Camera Trial'),
                          ),
                          const SizedBox(height: 16),
                          FilledButton.icon(
                            onPressed:
                                (_selectedTeam == null || _submitting)
                                    ? null
                                    : _submitMockRun,
                            icon: const Icon(Icons.cloud_upload_outlined),
                            label: Text(
                              _submitting
                                  ? 'Submitting…'
                                  : 'Submit Verification Run (Mock 202)',
                            ),
                          ),
                        ],
                      ),
          ),
        ],
      ),
    );
  }
}
