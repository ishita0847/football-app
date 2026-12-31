import 'package:flutter/material.dart';

import '../../../core/di/app_dependencies.dart';
import '../../../core/network/api_error.dart';
import '../../../core/widgets/async_state_view.dart';
import '../../../core/widgets/mock_mode_banner.dart';
import '../../../domain/models/models.dart';

/// Admin-only screen backed by `GET /users` and `POST /users`.
class StaffManagementScreen extends StatefulWidget {
  const StaffManagementScreen({super.key});

  @override
  State<StaffManagementScreen> createState() => _StaffManagementScreenState();
}

class _StaffManagementScreenState extends State<StaffManagementScreen> {
  bool _loading = true;
  bool _loadingMore = false;
  Object? _error;
  List<User> _users = const [];
  String? _nextCursor;

  @override
  void didChangeDependencies() {
    super.didChangeDependencies();
    if (_loading && _users.isEmpty && _error == null) {
      _loadUsers();
    }
  }

  Future<void> _loadUsers({bool append = false}) async {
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
      final page = await deps.adminService.listUsers(
        limit: deps.config.defaultPageLimit,
        cursor: append ? _nextCursor : null,
      );
      if (mounted) {
        setState(() {
          _users = append ? [..._users, ...page.items] : page.items;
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

  Future<void> _openCreateUserDialog() async {
    final deps = AppScope.of(context);
    final created = await showDialog<User>(
      context: context,
      builder: (_) => _CreateUserDialog(deps: deps),
    );
    if (created != null && mounted) {
      ScaffoldMessenger.of(context).showSnackBar(
        SnackBar(
          content: Text('Created ${created.role.label}: ${created.name}'),
          behavior: SnackBarBehavior.floating,
        ),
      );
      await _loadUsers();
    }
  }

  @override
  Widget build(BuildContext context) {
    final scheme = Theme.of(context).colorScheme;
    final isAdmin = AppScope.of(context).session.currentUser?.role ==
        UserRole.admin;

    return Scaffold(
      appBar: AppBar(title: const Text('Users & Staff')),
      floatingActionButton: isAdmin
          ? FloatingActionButton.extended(
              onPressed: _openCreateUserDialog,
              icon: const Icon(Icons.person_add_outlined),
              label: const Text('Add Staff'),
            )
          : null,
      body: Column(
        children: [
          const MockModeBanner(),
          Expanded(
            child: _loading
                ? const AsyncLoadingView(message: 'Loading staff accounts…')
                : _error != null
                    ? AsyncErrorView(error: _error!, onRetry: _loadUsers)
                    : _users.isEmpty
                        ? const EmptyStateView(
                            icon: Icons.manage_accounts_outlined,
                            title: 'No staff accounts found',
                          )
                        : RefreshIndicator(
                            onRefresh: _loadUsers,
                            child: ListView(
                              padding: const EdgeInsets.fromLTRB(16, 12, 16, 88),
                              children: [
                                for (final user in _users) ...[
                                  Card(
                                    child: ListTile(
                                      leading: CircleAvatar(
                                        backgroundColor:
                                            scheme.secondaryContainer,
                                        child: Text(
                                          user.name.isEmpty
                                              ? '?'
                                              : user.name[0].toUpperCase(),
                                          style: TextStyle(
                                            color: scheme.onSecondaryContainer,
                                            fontWeight: FontWeight.w700,
                                          ),
                                        ),
                                      ),
                                      title: Text(
                                        user.name,
                                        style: const TextStyle(
                                          fontWeight: FontWeight.w600,
                                        ),
                                      ),
                                      subtitle: Text(
                                        [
                                          user.role.label,
                                          if (user.email != null) user.email!,
                                          user.status,
                                        ].join(' · '),
                                      ),
                                    ),
                                  ),
                                  const SizedBox(height: 8),
                                ],
                                if (_nextCursor != null)
                                  Padding(
                                    padding: const EdgeInsets.only(top: 8),
                                    child: OutlinedButton(
                                      onPressed: _loadingMore
                                          ? null
                                          : () => _loadUsers(append: true),
                                      child: Text(
                                        _loadingMore
                                            ? 'Loading…'
                                            : 'Load more users',
                                      ),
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

class _CreateUserDialog extends StatefulWidget {
  const _CreateUserDialog({required this.deps});

  final AppDependencies deps;

  @override
  State<_CreateUserDialog> createState() => _CreateUserDialogState();
}

class _CreateUserDialogState extends State<_CreateUserDialog> {
  final _formKey = GlobalKey<FormState>();
  final _nameController = TextEditingController();
  final _emailController = TextEditingController();
  final _passwordController = TextEditingController();
  UserRole _role = UserRole.registrar;
  bool _submitting = false;
  String? _errorMessage;
  String? _idempotencyKey;

  @override
  void dispose() {
    _nameController.dispose();
    _emailController.dispose();
    _passwordController.dispose();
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
      final user = await widget.deps.adminService.createUser(
        CreateUserRequest(
          name: _nameController.text.trim(),
          email: _emailController.text.trim(),
          password: _passwordController.text,
          role: _role,
        ),
        idempotencyKey: _idempotencyKey,
      );
      if (mounted) Navigator.of(context).pop(user);
    } on ApiError catch (e) {
      if (mounted) setState(() => _errorMessage = e.message);
    } catch (_) {
      if (mounted) {
        setState(() => _errorMessage = 'Could not create user. Please retry.');
      }
    } finally {
      if (mounted) setState(() => _submitting = false);
    }
  }

  @override
  Widget build(BuildContext context) {
    return AlertDialog(
      title: const Text('Create Staff Account'),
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
                  style: TextStyle(
                    color: Theme.of(context).colorScheme.error,
                  ),
                ),
                const SizedBox(height: 10),
              ],
              TextFormField(
                controller: _nameController,
                decoration: const InputDecoration(labelText: 'Full name'),
                validator: (v) =>
                    (v == null || v.trim().isEmpty) ? 'Required' : null,
              ),
              const SizedBox(height: 10),
              TextFormField(
                controller: _emailController,
                keyboardType: TextInputType.emailAddress,
                decoration: const InputDecoration(labelText: 'Email'),
                validator: (v) =>
                    (v == null || !v.contains('@')) ? 'Enter valid email' : null,
              ),
              const SizedBox(height: 10),
              TextFormField(
                controller: _passwordController,
                obscureText: true,
                decoration: const InputDecoration(
                  labelText: 'Temporary password',
                ),
                validator: (v) =>
                    (v == null || v.length < 8) ? 'Min 8 characters' : null,
              ),
              const SizedBox(height: 12),
              DropdownButtonFormField<UserRole>(
                initialValue: _role,
                decoration: const InputDecoration(labelText: 'Role'),
                items: UserRole.values
                    .map(
                      (r) => DropdownMenuItem(value: r, child: Text(r.label)),
                    )
                    .toList(),
                onChanged: (v) {
                  if (v != null) setState(() => _role = v);
                },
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
