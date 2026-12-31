import 'dart:convert';
import 'dart:typed_data';

import 'package:dio/dio.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:football_app/core/config/app_config.dart';
import 'package:football_app/core/network/api_client.dart';
import 'package:football_app/core/network/token_storage.dart';
import 'package:football_app/domain/models/models.dart';
import 'package:football_app/services/admin_service.dart';
import 'package:football_app/services/auth_service.dart';

class _RouteStubAdapter implements HttpClientAdapter {
  _RouteStubAdapter(this.handler);

  final Future<ResponseBody> Function(RequestOptions options) handler;

  @override
  Future<ResponseBody> fetch(
    RequestOptions options,
    Stream<Uint8List>? requestStream,
    Future<void>? cancelFuture,
  ) =>
      handler(options);

  @override
  void close({bool force = false}) {}
}

ResponseBody _json(int code, [Map<String, dynamic>? body]) {
  return ResponseBody.fromString(
    body == null ? '' : jsonEncode(body),
    code,
    headers: {
      Headers.contentTypeHeader: ['application/json'],
    },
  );
}

void main() {
  test('HttpAuthService & HttpAdminService match Zoya draft v0.1 contract', () async {
    final storage = InMemoryTokenStorage();
    final requests = <RequestOptions>[];

    final dio = Dio(BaseOptions(baseUrl: 'https://mock.onrender.com/api/v1'))
      ..httpClientAdapter = _RouteStubAdapter((options) async {
        requests.add(options);
        return switch ((options.method, options.path)) {
          ('POST', '/auth/login') => _json(200, {
              'access_token': 'mock-token',
              'expires_at': '2027-01-05T18:00:00Z',
              'user': {'id': 'u-1', 'name': 'Test Referee', 'role': 'referee'},
            }),
          ('GET', '/auth/me') => _json(200, {
              'id': 'u-1',
              'name': 'Test Referee',
              'role': 'referee',
            }),
          ('GET', '/users') => _json(200, {
              'items': [
                {
                  'id': 'u-2',
                  'name': 'Test Registrar',
                  'email': 'reg@example.com',
                  'role': 'registrar',
                  'status': 'active',
                },
              ],
              'next_cursor': null,
            }),
          ('POST', '/users') => _json(201, {
              'id': 'u-2',
              'name': 'Test Registrar',
              'email': 'reg@example.com',
              'role': 'registrar',
              'status': 'active',
            }),
          ('PUT', '/teams/tm-1/staff') => _json(200, {
              'user_ids': ['u-1', 'u-2'],
            }),
          ('POST', '/tournaments') => _json(201, {
              'id': 't-1',
              'name': 'Test Cup',
              'start_date': '2027-02-01',
              'end_date': '2027-02-07',
              'status': 'active',
            }),
          ('GET', '/teams') => _json(200, {
              'items': [
                {
                  'id': 'tm-1',
                  'tournament_id': 't-1',
                  'name': 'Lions',
                  'age_group': 'U15',
                  'player_count': 20,
                  'photos_completed': 16,
                  'logo_url': null,
                },
              ],
              'next_cursor': null,
            }),
          ('POST', '/teams') => _json(201, {
              'id': 'tm-1',
              'tournament_id': 't-1',
              'name': 'Lions',
              'age_group': 'U15',
            }),
          ('GET', '/teams/tm-1/players') => _json(200, {
              'items': [
                {
                  'id': 'p-1',
                  'team_id': 'tm-1',
                  'full_name': 'Test Player',
                  'crs_id': 'PL0000000001',
                  'jersey_number': 7,
                  'status': 'active',
                  'consent_status': 'given',
                  'face_sample_count': 0,
                },
              ],
              'next_cursor': null,
            }),
          ('POST', '/auth/logout') => _json(204),
          _ => _json(404, {
              'error': {'code': 'not_found', 'message': 'Unexpected route'},
            }),
        };
      });

    final client = ApiClient(
      config: const AppConfig(
        apiBaseUrl: 'https://mock.onrender.com/api/v1',
        useLocalMocks: false,
        maxUploadBytes: 10 * 1024 * 1024,
      ),
      tokenStorage: storage,
      dio: dio,
      delayFn: (_) async {},
    );

    final auth = HttpAuthService(client: client, tokenStorage: storage);
    final admin = HttpAdminService(client: client);

    final login = await auth.login(
      email: 'ref@example.com',
      password: 'test-password',
    );
    expect(login.user.id, 'u-1');
    expect((await storage.readSession())?.accessToken, 'mock-token');

    final me = await auth.getCurrentUser();
    expect(me.role, UserRole.referee);

    final usersPage = await admin.listUsers();
    expect(usersPage.items.single.id, 'u-2');

    final createdUser = await admin.createUser(
      const CreateUserRequest(
        name: 'Test Registrar',
        email: 'reg@example.com',
        password: 'temporary-password',
        role: UserRole.registrar,
      ),
    );
    expect(createdUser.status, 'active');

    final staff = await admin.assignTeamStaff(
      teamId: 'tm-1',
      assignment: const TeamStaffAssignment(userIds: ['u-1', 'u-2']),
    );
    expect(staff.userIds, ['u-1', 'u-2']);

    final tournament = await admin.createTournament(
      const CreateTournamentRequest(
        name: 'Test Cup',
        startDate: '2027-02-01',
        endDate: '2027-02-07',
      ),
    );
    expect(tournament.id, 't-1');

    final teamsPage = await admin.listTeams(tournamentId: 't-1');
    expect(teamsPage.items.single.photoProgressLabel, '16/20');

    final createdTeam = await admin.createTeam(
      const CreateTeamRequest(
        tournamentId: 't-1',
        name: 'Lions',
        ageGroup: AgeGroup.u15,
      ),
    );
    expect(createdTeam.id, 'tm-1');

    final roster = await admin.listTeamPlayers(teamId: 'tm-1');
    expect(roster.items.single.crsId, 'PL0000000001');
    expect(roster.items.single.toJson().containsKey('consent_status'), isFalse);

    await auth.logout();
    expect(await storage.readSession(), isNull);

    // Ensure PUT /teams/tm-1/staff sent exact {"user_ids": ["u-1", "u-2"]} body.
    final staffReq = requests.firstWhere((r) => r.path == '/teams/tm-1/staff');
    expect(staffReq.data, {'user_ids': ['u-1', 'u-2']});
  });
}
