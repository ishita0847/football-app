import 'dart:convert';
import 'dart:typed_data';

import 'package:dio/dio.dart';
import 'package:flutter_test/flutter_test.dart';
import 'package:football_app/core/config/app_config.dart';
import 'package:football_app/core/network/api_client.dart';
import 'package:football_app/core/network/api_error.dart';
import 'package:football_app/core/network/paginated_response.dart';
import 'package:football_app/core/network/token_storage.dart';

class _StubAdapter implements HttpClientAdapter {
  _StubAdapter(this.handler);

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

ResponseBody _jsonBody(
  int statusCode,
  Map<String, dynamic> body, {
  Map<String, List<String>>? headers,
}) {
  return ResponseBody.fromString(
    jsonEncode(body),
    statusCode,
    headers: {
      Headers.contentTypeHeader: ['application/json'],
      ...?headers,
    },
  );
}

void main() {
  AppConfig makeConfig() => const AppConfig(
        apiBaseUrl: 'https://api.example.com/api/v1',
        useLocalMocks: false,
        maxUploadBytes: 10 * 1024 * 1024,
      );

  test('AppConfig.normalizeBaseUrl appends /api/v1 cleanly', () {
    expect(
      AppConfig.normalizeBaseUrl('https://mock.onrender.com/'),
      'https://mock.onrender.com/api/v1',
    );
    expect(
      AppConfig.normalizeBaseUrl('https://mock.onrender.com/api/v1'),
      'https://mock.onrender.com/api/v1',
    );
    expect(AppConfig.normalizeBaseUrl(''), '');
  });

  test('buildPaginationQuery clamps limit to max 100', () {
    final query = buildPaginationQuery(limit: 250, cursor: 'abc');
    expect(query['limit'], 100);
    expect(query['cursor'], 'abc');
  });

  test('injects Bearer token on authenticated GET and omits on /auth/login', () async {
    final storage = InMemoryTokenStorage();
    await storage.saveSession(
      accessToken: 'test-token-123',
      expiresAt: DateTime.now().toUtc().add(const Duration(hours: 1)),
    );

    final recorded = <RequestOptions>[];
    final dio = Dio(BaseOptions(baseUrl: 'https://api.example.com/api/v1'))
      ..httpClientAdapter = _StubAdapter((options) async {
        recorded.add(options);
        return _jsonBody(200, {'ok': true});
      });

    final client = ApiClient(
      config: makeConfig(),
      tokenStorage: storage,
      dio: dio,
      delayFn: (_) async {},
    );

    await client.post('/auth/login', data: {'email': 'a@b.c', 'password': 'x'});
    await client.post('/auth/logout');
    await client.get('/auth/me');

    expect(recorded[0].headers['Authorization'], isNull);
    expect(recorded[0].headers['Idempotency-Key'], isNull);

    expect(recorded[1].headers['Authorization'], 'Bearer test-token-123');
    expect(recorded[1].headers['Idempotency-Key'], isNull);

    expect(recorded[2].headers['Authorization'], 'Bearer test-token-123');
  });

  test('retries 503 and request_in_progress with 2s/4s/8s backoff and same Idempotency-Key', () async {
    final storage = InMemoryTokenStorage();
    await storage.saveSession(
      accessToken: 'tok',
      expiresAt: DateTime.now().toUtc().add(const Duration(hours: 1)),
    );

    final delays = <Duration>[];
    final keys = <String?>[];
    var calls = 0;

    final dio = Dio(BaseOptions(baseUrl: 'https://api.example.com/api/v1'))
      ..httpClientAdapter = _StubAdapter((options) async {
        calls++;
        keys.add(options.headers['Idempotency-Key']?.toString());
        if (calls == 1) {
          return _jsonBody(503, {
            'error': {
              'code': 'service_unavailable',
              'message': 'Busy',
              'request_id': 'req-1',
            },
          });
        }
        if (calls == 2) {
          return _jsonBody(409, {
            'error': {
              'code': 'request_in_progress',
              'message': 'Still running',
              'request_id': 'req-2',
            },
          });
        }
        return _jsonBody(201, {'id': 'team-1'});
      });

    final client = ApiClient(
      config: makeConfig(),
      tokenStorage: storage,
      dio: dio,
      delayFn: (d) async => delays.add(d),
    );

    final res = await client.post('/teams', data: {'name': 'Falcons'});
    expect(res.statusCode, 201);
    expect(calls, 3);
    expect(delays, const [Duration(seconds: 2), Duration(seconds: 4)]);
    expect(keys.first, isNotNull);
    expect(keys.toSet().length, 1); // Exact same key reused on every retry.
  });

  test('respects Retry-After on 429 when longer than backoff', () async {
    final storage = InMemoryTokenStorage();
    await storage.saveSession(
      accessToken: 'tok',
      expiresAt: DateTime.now().toUtc().add(const Duration(hours: 1)),
    );

    final delays = <Duration>[];
    var calls = 0;

    final dio = Dio(BaseOptions(baseUrl: 'https://api.example.com/api/v1'))
      ..httpClientAdapter = _StubAdapter((options) async {
        calls++;
        if (calls == 1) {
          return _jsonBody(
            429,
            {
              'error': {
                'code': 'rate_limited',
                'message': 'Slow down',
                'request_id': 'req-429',
              },
            },
            headers: {
              'retry-after': ['6'],
            },
          );
        }
        return _jsonBody(200, {'items': [], 'next_cursor': null});
      });

    final client = ApiClient(
      config: makeConfig(),
      tokenStorage: storage,
      dio: dio,
      delayFn: (d) async => delays.add(d),
    );

    await client.get('/tournaments');
    expect(delays, const [Duration(seconds: 6)]);
  });

  test('does NOT auto-retry non-retryable 4xx errors and parses envelope', () async {
    final storage = InMemoryTokenStorage();
    await storage.saveSession(
      accessToken: 'tok',
      expiresAt: DateTime.now().toUtc().add(const Duration(hours: 1)),
    );

    var calls = 0;
    final dio = Dio(BaseOptions(baseUrl: 'https://api.example.com/api/v1'))
      ..httpClientAdapter = _StubAdapter((options) async {
        calls++;
        return _jsonBody(422, {
          'error': {
            'code': 'validation_error',
            'message': 'CRS ID is already registered.',
            'details': {'field': 'crs_id'},
            'request_id': 'req-422',
          },
        });
      });

    final client = ApiClient(
      config: makeConfig(),
      tokenStorage: storage,
      dio: dio,
      delayFn: (_) async {},
    );

    try {
      await client.post('/teams', data: {});
      fail('Expected ApiError');
    } on ApiError catch (err) {
      expect(calls, 1);
      expect(err.statusCode, 422);
      expect(err.code, 'validation_error');
      expect(err.message, 'CRS ID is already registered.');
      expect(err.details?['field'], 'crs_id');
      expect(err.requestId, 'req-422');
    }
  });

  test('401 token_expired clears storage and triggers onUnauthorized', () async {
    final storage = InMemoryTokenStorage();
    await storage.saveSession(
      accessToken: 'expired-tok',
      expiresAt: DateTime.now().toUtc().add(const Duration(hours: 1)),
    );

    ApiError? redirectedWith;
    final dio = Dio(BaseOptions(baseUrl: 'https://api.example.com/api/v1'))
      ..httpClientAdapter = _StubAdapter((options) async {
        return _jsonBody(401, {
          'error': {
            'code': 'token_expired',
            'message': 'Token expired',
            'request_id': 'req-401',
          },
        });
      });

    final client = ApiClient(
      config: makeConfig(),
      tokenStorage: storage,
      dio: dio,
      onUnauthorized: (err) => redirectedWith = err,
    );

    await expectLater(client.get('/auth/me'), throwsA(isA<ApiError>()));
    expect(await storage.readSession(), isNull);
    expect(redirectedWith?.code, 'token_expired');
  });
}
