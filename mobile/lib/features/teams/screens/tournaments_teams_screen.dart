import 'package:flutter/material.dart';

import '../../../core/di/app_dependencies.dart';
import '../../../core/network/api_error.dart';
import '../../../core/routing/app_routes.dart';
import '../../../core/widgets/async_state_view.dart';
import '../../../core/widgets/mock_mode_banner.dart';
import '../../../core/widgets/team_progress_bar.dart';
import '../../../domain/models/models.dart';

class TournamentsTeamsScreen extends StatefulWidget {
  const TournamentsTeamsScreen({super.key});

  @override
  State<TournamentsTeamsScreen> createState() => _TournamentsTeamsScreenState();
}

class _TournamentsTeamsScreenState extends State<TournamentsTeamsScreen> {
  bool _loading = true;
  bool _loadingMoreTeams = false;
  Object? _error;
  List<Tournament> _tournaments = const [];
  List<Team> _teams = const [];
  String? _selectedTournamentId;
  String? _teamsNextCursor;

  @override
  void didChangeDependencies() {
    super.didChangeDependencies();
    if (_loading && _tournaments.isEmpty && _error == null) {
      _loadData();
    }
  }

  Future<void> _loadData() async {
    final deps = AppScope.of(context);
    setState(() {
      _loading = true;
      _error = null;
    });

    try {
      final tPage = await deps.adminService.listTournaments(
        limit: deps.config.defaultPageLimit,
      );
      final selectedId = _selectedTournamentId ??
          (tPage.items.isNotEmpty ? tPage.items.first.id : null);
      final teamsPage = await deps.adminService.listTeams(
        tournamentId: selectedId,
        limit: deps.config.defaultPageLimit,
      );
      if (mounted) {
        setState(() {
          _tournaments = tPage.items;
          _selectedTournamentId = selectedId;
          _teams = teamsPage.items;
          _teamsNextCursor = teamsPage.nextCursor;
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

  Future<void> _loadMoreTeams() async {
    if (_teamsNextCursor == null || _loadingMoreTeams) return;
    final deps = AppScope.of(context);
    setState(() => _loadingMoreTeams = true);
    try {
      final page = await deps.adminService.listTeams(
        tournamentId: _selectedTournamentId,
        limit: deps.config.defaultPageLimit,
        cursor: _teamsNextCursor,
      );
      if (mounted) {
        setState(() {
          _teams = [..._teams, ...page.items];
          _teamsNextCursor = page.nextCursor;
          _loadingMoreTeams = false;
        });
      }
    } catch (_) {
      if (mounted) setState(() => _loadingMoreTeams = false);
    }
  }

  Future<void> _openCreateTournamentDialog() async {
    final deps = AppScope.of(context);
    final created = await showDialog<Tournament>(
      context: context,
      builder: (_) => _CreateTournamentDialog(deps: deps),
    );
    if (created != null && mounted) {
      setState(() => _selectedTournamentId = created.id);
      await _loadData();
    }
  }

  Future<void> _openCreateTeamDialog() async {
    final tournamentId = _selectedTournamentId;
    if (tournamentId == null) {
      ScaffoldMessenger.of(context).showSnackBar(
        const SnackBar(content: Text('Create a tournament first.')),
      );
      return;
    }
    final deps = AppScope.of(context);
    final created = await showDialog<Team>(
      context: context,
      builder: (_) => _CreateTeamDialog(
        deps: deps,
        tournamentId: tournamentId,
      ),
    );
    if (created != null && mounted) {
      await _loadData();
    }
  }

  @override
  Widget build(BuildContext context) {
    final theme = Theme.of(context);
    final isAdmin =
        AppScope.of(context).session.currentUser?.role == UserRole.admin;

    return Scaffold(
      appBar: AppBar(
        title: const Text('Tournaments & Teams'),
        actions: [
          if (isAdmin)
            IconButton(
              tooltip: 'Create tournament',
              onPressed: _openCreateTournamentDialog,
              icon: const Icon(Icons.emoji_events_outlined),
            ),
        ],
      ),
      floatingActionButton: isAdmin
          ? FloatingActionButton.extended(
              onPressed: _openCreateTeamDialog,
              icon: const Icon(Icons.group_add_outlined),
              label: const Text('New Team'),
            )
          : null,
      body: Column(
        children: [
          const MockModeBanner(),
          Expanded(
            child: _loading
                ? const AsyncLoadingView(message: 'Loading teams…')
                : _error != null
                    ? AsyncErrorView(error: _error!, onRetry: _loadData)
                    : RefreshIndicator(
                        onRefresh: _loadData,
                        child: ListView(
                          padding: const EdgeInsets.fromLTRB(16, 16, 16, 88),
                          children: [
                            if (_tournaments.isNotEmpty) ...[
                              Text(
                                'Tournament',
                                style: theme.textTheme.labelLarge,
                              ),
                              const SizedBox(height: 8),
                              Wrap(
                                spacing: 8,
                                runSpacing: 6,
                                children: _tournaments.map((t) {
                                  return ChoiceChip(
                                    label: Text(t.name),
                                    selected: t.id == _selectedTournamentId,
                                    onSelected: (_) {
                                      setState(
                                        () => _selectedTournamentId = t.id,
                                      );
                                      _loadData();
                                    },
                                  );
                                }).toList(),
                              ),
                              const SizedBox(height: 16),
                            ],
                            if (_teams.isEmpty)
                              const EmptyStateView(
                                icon: Icons.groups_outlined,
                                title: 'No teams yet',
                                subtitle:
                                    'Admins can create a U15 or U17 team here.',
                              )
                            else ...[
                              for (final team in _teams) ...[
                                TeamSummaryCard(
                                  team: team,
                                  trailing: const Icon(Icons.chevron_right),
                                  onTap: () => Navigator.of(context).pushNamed(
                                    AppRoutes.teamRoster,
                                    arguments: TeamRouteArgs(team: team),
                                  ),
                                ),
                                const SizedBox(height: 10),
                              ],
                              if (_teamsNextCursor != null)
                                OutlinedButton(
                                  onPressed: _loadingMoreTeams
                                      ? null
                                      : _loadMoreTeams,
                                  child: Text(
                                    _loadingMoreTeams
                                        ? 'Loading…'
                                        : 'Load more teams',
                                  ),
                                ),
                            ],
                          ],
                        ),
                      ),
          ),
        ],
      ),
    );
  }
}

class _CreateTournamentDialog extends StatefulWidget {
  const _CreateTournamentDialog({required this.deps});

  final AppDependencies deps;

  @override
  State<_CreateTournamentDialog> createState() =>
      _CreateTournamentDialogState();
}

class _CreateTournamentDialogState extends State<_CreateTournamentDialog> {
  final _formKey = GlobalKey<FormState>();
  final _nameController = TextEditingController();
  final _startController = TextEditingController(text: '2027-02-01');
  final _endController = TextEditingController(text: '2027-02-07');
  bool _submitting = false;
  String? _errorMessage;
  String? _idempotencyKey;

  static final _isoDateRegex = RegExp(r'^\d{4}-\d{2}-\d{2}$');

  @override
  void dispose() {
    _nameController.dispose();
    _startController.dispose();
    _endController.dispose();
    super.dispose();
  }

  Future<void> _submit() async {
    if (!_formKey.currentState!.validate() || _submitting) return;
    _idempotencyKey ??= widget.deps.idempotencyKeys.nextKey();
    setState(() {
      _submitting = true;
      _errorMessage = null;
    });
    try {
      final created = await widget.deps.adminService.createTournament(
        CreateTournamentRequest(
          name: _nameController.text.trim(),
          startDate: _startController.text.trim(),
          endDate: _endController.text.trim(),
        ),
        idempotencyKey: _idempotencyKey,
      );
      if (mounted) Navigator.of(context).pop(created);
    } on ApiError catch (e) {
      if (mounted) setState(() => _errorMessage = e.message);
    } catch (_) {
      if (mounted) {
        setState(() => _errorMessage = 'Could not create tournament.');
      }
    } finally {
      if (mounted) setState(() => _submitting = false);
    }
  }

  @override
  Widget build(BuildContext context) {
    return AlertDialog(
      title: const Text('Create Tournament'),
      content: SingleChildScrollView(
        child: Form(
          key: _formKey,
          child: Column(
            mainAxisSize: MainAxisSize.min,
            crossAxisAlignment: CrossAxisAlignment.stretch,
            children: [
              if (_errorMessage != null) ...[
                Text(
                  _errorMessage!,
                  style: TextStyle(color: Theme.of(context).colorScheme.error),
                ),
                const SizedBox(height: 10),
              ],
              TextFormField(
                controller: _nameController,
                decoration: const InputDecoration(labelText: 'Tournament name'),
                validator: (v) =>
                    (v == null || v.trim().isEmpty) ? 'Required' : null,
              ),
              const SizedBox(height: 10),
              TextFormField(
                controller: _startController,
                decoration: const InputDecoration(
                  labelText: 'Start date (YYYY-MM-DD)',
                ),
                validator: (v) => (v == null || !_isoDateRegex.hasMatch(v.trim()))
                    ? 'Use YYYY-MM-DD'
                    : null,
              ),
              const SizedBox(height: 10),
              TextFormField(
                controller: _endController,
                decoration: const InputDecoration(
                  labelText: 'End date (YYYY-MM-DD)',
                ),
                validator: (v) => (v == null || !_isoDateRegex.hasMatch(v.trim()))
                    ? 'Use YYYY-MM-DD'
                    : null,
              ),
            ],
          ),
        ),
      ),
      actions: [
        TextButton(
          onPressed: _submitting ? null : () => Navigator.of(context).pop(),
          child: const Text('Cancel'),
        ),
        FilledButton(
          onPressed: _submitting ? null : _submit,
          child: Text(_submitting ? 'Creating…' : 'Create'),
        ),
      ],
    );
  }
}

class _CreateTeamDialog extends StatefulWidget {
  const _CreateTeamDialog({
    required this.deps,
    required this.tournamentId,
  });

  final AppDependencies deps;
  final String tournamentId;

  @override
  State<_CreateTeamDialog> createState() => _CreateTeamDialogState();
}

class _CreateTeamDialogState extends State<_CreateTeamDialog> {
  final _formKey = GlobalKey<FormState>();
  final _nameController = TextEditingController();
  AgeGroup _ageGroup = AgeGroup.u15;
  bool _submitting = false;
  String? _errorMessage;
  String? _idempotencyKey;

  @override
  void dispose() {
    _nameController.dispose();
    super.dispose();
  }

  Future<void> _submit() async {
    if (!_formKey.currentState!.validate() || _submitting) return;
    _idempotencyKey ??= widget.deps.idempotencyKeys.nextKey();
    setState(() {
      _submitting = true;
      _errorMessage = null;
    });
    try {
      final created = await widget.deps.adminService.createTeam(
        CreateTeamRequest(
          tournamentId: widget.tournamentId,
          name: _nameController.text.trim(),
          ageGroup: _ageGroup,
        ),
        idempotencyKey: _idempotencyKey,
      );
      if (mounted) Navigator.of(context).pop(created);
    } on ApiError catch (e) {
      if (mounted) setState(() => _errorMessage = e.message);
    } catch (_) {
      if (mounted) setState(() => _errorMessage = 'Could not create team.');
    } finally {
      if (mounted) setState(() => _submitting = false);
    }
  }

  @override
  Widget build(BuildContext context) {
    return AlertDialog(
      title: const Text('Create Team'),
      content: Form(
        key: _formKey,
        child: Column(
          mainAxisSize: MainAxisSize.min,
          crossAxisAlignment: CrossAxisAlignment.stretch,
          children: [
            if (_errorMessage != null) ...[
              Text(
                _errorMessage!,
                style: TextStyle(color: Theme.of(context).colorScheme.error),
              ),
              const SizedBox(height: 10),
            ],
            TextFormField(
              controller: _nameController,
              decoration: const InputDecoration(labelText: 'Team name'),
              validator: (v) =>
                  (v == null || v.trim().isEmpty) ? 'Required' : null,
            ),
            const SizedBox(height: 12),
            DropdownButtonFormField<AgeGroup>(
              initialValue: _ageGroup,
              decoration: const InputDecoration(labelText: 'Age group'),
              items: AgeGroup.values
                  .map(
                    (g) => DropdownMenuItem(
                      value: g,
                      child: Text('${g.apiValue} (${g.label})'),
                    ),
                  )
                  .toList(),
              onChanged: (v) {
                if (v != null) setState(() => _ageGroup = v);
              },
            ),
          ],
        ),
      ),
      actions: [
        TextButton(
          onPressed: _submitting ? null : () => Navigator.of(context).pop(),
          child: const Text('Cancel'),
        ),
        FilledButton(
          onPressed: _submitting ? null : _submit,
          child: Text(_submitting ? 'Creating…' : 'Create'),
        ),
      ],
    );
  }
}
