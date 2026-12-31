import 'package:flutter/material.dart';

import '../../../core/di/app_dependencies.dart';
import '../../../core/network/api_error.dart';
import '../../../core/routing/app_routes.dart';
import '../../../core/widgets/async_state_view.dart';
import '../../../core/widgets/mock_mode_banner.dart';
import '../../../core/widgets/team_progress_bar.dart';
import '../../../domain/models/models.dart';

class TeamRosterScreen extends StatefulWidget {
  const TeamRosterScreen({super.key, required this.team});

  final Team team;

  @override
  State<TeamRosterScreen> createState() => _TeamRosterScreenState();
}

class _TeamRosterScreenState extends State<TeamRosterScreen> {
  bool _loading = true;
  bool _loadingMore = false;
  Object? _error;
  List<Player> _players = const [];
  String? _nextCursor;

  @override
  void didChangeDependencies() {
    super.didChangeDependencies();
    if (_loading && _players.isEmpty && _error == null) {
      _loadPlayers();
    }
  }

  Future<void> _loadPlayers({bool append = false}) async {
    final deps = AppScope.of(context);
    setState(() {
      if (append) {
        _loadingMore = true;
      } else {
        _loading = true;
        _error = null;
      }
    });
    try {
      final page = await deps.adminService.listTeamPlayers(
        teamId: widget.team.id,
        limit: deps.config.defaultPageLimit,
        cursor: append ? _nextCursor : null,
      );
      if (mounted) {
        setState(() {
          _players = append ? [..._players, ...page.items] : page.items;
          _nextCursor = page.nextCursor;
          _loading = false;
          _loadingMore = false;
        });
      }
    } catch (e) {
      if (mounted) {
        setState(() {
          if (!append) _error = e;
          _loading = false;
          _loadingMore = false;
        });
      }
    }
  }

  Future<void> _openAssignStaffDialog() async {
    final deps = AppScope.of(context);
    final saved = await showDialog<TeamStaffAssignment>(
      context: context,
      builder: (_) => _AssignStaffDialog(
        deps: deps,
        team: widget.team,
      ),
    );
    if (saved != null && mounted) {
      ScaffoldMessenger.of(context).showSnackBar(
        SnackBar(
          content: Text(
            'Assigned ${saved.userIds.length} staff member(s) to ${widget.team.name}.',
          ),
          behavior: SnackBarBehavior.floating,
        ),
      );
    }
  }

  @override
  Widget build(BuildContext context) {
    final scheme = Theme.of(context).colorScheme;
    final isAdmin =
        AppScope.of(context).session.currentUser?.role == UserRole.admin;

    return Scaffold(
      appBar: AppBar(
        title: Text(widget.team.name),
        actions: [
          if (isAdmin)
            IconButton(
              tooltip: 'Assign staff',
              onPressed: _openAssignStaffDialog,
              icon: const Icon(Icons.group_outlined),
            ),
        ],
      ),
      floatingActionButton: FloatingActionButton.extended(
        onPressed: () => Navigator.of(context).pushNamed(
          AppRoutes.playerForm,
          arguments: PlayerFormRouteArgs(team: widget.team),
        ),
        icon: const Icon(Icons.person_add_outlined),
        label: const Text('Add Player'),
      ),
      body: Column(
        children: [
          const MockModeBanner(),
          Padding(
            padding: const EdgeInsets.fromLTRB(16, 12, 16, 4),
            child: TeamSummaryCard(team: widget.team),
          ),
          Expanded(
            child: _loading
                ? const AsyncLoadingView(message: 'Loading roster…')
                : _error != null
                    ? AsyncErrorView(error: _error!, onRetry: _loadPlayers)
                    : _players.isEmpty
                        ? const EmptyStateView(
                            icon: Icons.person_outline,
                            title: 'No players registered',
                            subtitle:
                                'Tap Add Player to enter details and capture a registration photo.',
                          )
                        : RefreshIndicator(
                            onRefresh: _loadPlayers,
                            child: ListView(
                              padding: const EdgeInsets.fromLTRB(16, 8, 16, 88),
                              children: [
                                for (final player in _players) ...[
                                  Card(
                                    child: ListTile(
                                      leading: CircleAvatar(
                                        backgroundColor:
                                            player.hasRegistrationPhoto
                                                ? scheme.primaryContainer
                                                : scheme
                                                    .surfaceContainerHighest,
                                        child: Text(
                                          player.jerseyNumber?.toString() ??
                                              '#',
                                          style: TextStyle(
                                            fontWeight: FontWeight.w700,
                                            color: player.hasRegistrationPhoto
                                                ? scheme.onPrimaryContainer
                                                : scheme.onSurfaceVariant,
                                          ),
                                        ),
                                      ),
                                      title: Text(
                                        player.fullName,
                                        style: const TextStyle(
                                          fontWeight: FontWeight.w600,
                                        ),
                                      ),
                                      subtitle: Text(
                                        'CRS ID: ${player.crsId} · '
                                        '${player.faceSampleCount} photo(s)',
                                      ),
                                    ),
                                  ),
                                  const SizedBox(height: 8),
                                ],
                                if (_nextCursor != null)
                                  OutlinedButton(
                                    onPressed: _loadingMore
                                        ? null
                                        : () => _loadPlayers(append: true),
                                    child: Text(
                                      _loadingMore
                                          ? 'Loading…'
                                          : 'Load more players',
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

class _AssignStaffDialog extends StatefulWidget {
  const _AssignStaffDialog({
    required this.deps,
    required this.team,
  });

  final AppDependencies deps;
  final Team team;

  @override
  State<_AssignStaffDialog> createState() => _AssignStaffDialogState();
}

class _AssignStaffDialogState extends State<_AssignStaffDialog> {
  bool _loading = true;
  bool _saving = false;
  String? _errorMessage;
  List<User> _users = const [];
  final Set<String> _selectedIds = {};

  @override
  void initState() {
    super.initState();
    _loadUsers();
  }

  Future<void> _loadUsers() async {
    try {
      final page = await widget.deps.adminService.listUsers(limit: 100);
      if (mounted) {
        setState(() {
          _users = page.items;
          _loading = false;
        });
      }
    } on ApiError catch (e) {
      if (mounted) {
        setState(() {
          _errorMessage = e.message;
          _loading = false;
        });
      }
    } catch (_) {
      if (mounted) {
        setState(() {
          _errorMessage = 'Could not load staff list.';
          _loading = false;
        });
      }
    }
  }

  Future<void> _save() async {
    setState(() {
      _saving = true;
      _errorMessage = null;
    });
    try {
      final result = await widget.deps.adminService.assignTeamStaff(
        teamId: widget.team.id,
        assignment: TeamStaffAssignment(userIds: _selectedIds.toList()),
      );
      if (mounted) Navigator.of(context).pop(result);
    } on ApiError catch (e) {
      if (mounted) setState(() => _errorMessage = e.message);
    } catch (_) {
      if (mounted) setState(() => _errorMessage = 'Could not save assignment.');
    } finally {
      if (mounted) setState(() => _saving = false);
    }
  }

  @override
  Widget build(BuildContext context) {
    return AlertDialog(
      title: Text('Assign Staff · ${widget.team.name}'),
      content: SizedBox(
        width: double.maxFinite,
        child: _loading
            ? const Padding(
                padding: EdgeInsets.all(24),
                child: Center(child: CircularProgressIndicator()),
              )
            : Column(
                mainAxisSize: MainAxisSize.min,
                children: [
                  if (_errorMessage != null)
                    Padding(
                      padding: const EdgeInsets.only(bottom: 8),
                      child: Text(
                        _errorMessage!,
                        style: TextStyle(
                          color: Theme.of(context).colorScheme.error,
                        ),
                      ),
                    ),
                  Flexible(
                    child: ListView(
                      shrinkWrap: true,
                      children: [
                        for (final user in _users)
                          CheckboxListTile(
                            contentPadding: EdgeInsets.zero,
                            value: _selectedIds.contains(user.id),
                            title: Text(user.name),
                            subtitle: Text(
                              '${user.role.label}${user.email != null ? ' · ${user.email}' : ''}',
                            ),
                            onChanged: (checked) {
                              setState(() {
                                if (checked == true) {
                                  _selectedIds.add(user.id);
                                } else {
                                  _selectedIds.remove(user.id);
                                }
                              });
                            },
                          ),
                      ],
                    ),
                  ),
                ],
              ),
      ),
      actions: [
        TextButton(
          onPressed: _saving ? null : () => Navigator.of(context).pop(),
          child: const Text('Cancel'),
        ),
        FilledButton(
          onPressed: (_loading || _saving) ? null : _save,
          child: Text(_saving ? 'Saving…' : 'Save'),
        ),
      ],
    );
  }
}
