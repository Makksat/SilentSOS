# Тревоги на телефон через свой ntfy

SilentSOS может отправлять тревогу на твой телефон через **свой** сервер
[ntfy](https://docs.ntfy.sh/), запущенный на этом же Mac. Облако для текста
тревоги не нужно.

Что уходит на телефон: уровень (standard / critical), что случилось
(создан / повышен), место (`Demo Zone · Station 01`), время UTC и id инцидента.
Кадров, картинок, landmarks и текста моделей там нет. Вызов служб остаётся
симулированным: SilentSOS никуда не звонит и не шлёт SMS.

По умолчанию функция выключена. Если ntfy недоступен, инцидент всё равно
создаётся и виден на экране оператора; в логе будет `phone alert NOT delivered`.

Проверено по официальной документации ntfy 12.12.2026, версия сервера
**v2.38.4** (выпуск 08.12.2026, security-релиз).

## 0. Что нужно

- Docker Desktop на Mac. Он уже установлен, но сейчас не запущен.
  Сервер ntfy официально не поддерживается на macOS напрямую, поэтому только Docker.
- Приложение ntfy на телефоне (App Store или Google Play / F-Droid).
- Телефон и Mac в одной Wi-Fi сети. IP Mac узнай командой
  `ipconfig getifaddr en0`; ниже он записан как `MAC_IP`, подставь свой. Лучше закрепить его в роутере (DHCP reservation),
  иначе после смены IP телефон перестанет получать тревоги.

## 1. Запустить ntfy на Mac (один раз)

Открой Docker Desktop, дождись «Engine running». Потом в терминале:

```bash
mkdir -p ~/silentsos-ntfy/etc ~/silentsos-ntfy/lib ~/silentsos-ntfy/cache
```

```bash
cat > ~/silentsos-ntfy/etc/server.yml <<'EOF'
base-url: "http://MAC_IP:8080"
listen-http: ":80"
# Закрытый сервер: без логина ничего нельзя читать и писать.
auth-file: "/var/lib/ntfy/user.db"
auth-default-access: "deny-all"
# Сообщения хранятся только на этом Mac, 12 часов, чтобы телефон догнал пропущенное.
cache-file: "/var/cache/ntfy/cache.db"
cache-duration: "12h"
# Только для iPhone, см. раздел 3. Для Android оставь закомментированным.
# upstream-base-url: "https://ntfy.sh"
EOF
```

```bash
docker run -d --name silentsos-ntfy --restart unless-stopped -p 8080:80 -v ~/silentsos-ntfy/etc:/etc/ntfy -v ~/silentsos-ntfy/lib:/var/lib/ntfy -v ~/silentsos-ntfy/cache:/var/cache/ntfy binwiederhier/ntfy:v2.38.4@sha256:921f9adcb8687d2e72904519b572f7dafdcba51fc37984d0df5466c88ec15559 serve
```

Версия закреплена тегом и digest, чтобы образ не поменялся молча.
Если macOS спросит про входящие соединения, разреши: иначе телефон не достучится.

Два пользователя: `silentsos` только пишет (сервис), `phone` только читает (телефон).
Каждая команда спросит пароль, придумай свой:

```bash
docker exec -it silentsos-ntfy ntfy user add silentsos
```

```bash
docker exec -it silentsos-ntfy ntfy user add phone
```

```bash
docker exec silentsos-ntfy ntfy access silentsos silentsos-alerts wo
```

```bash
docker exec silentsos-ntfy ntfy access phone silentsos-alerts ro
```

Токен для сервиса (начинается с `tk_`):

```bash
docker exec silentsos-ntfy ntfy token add --label=silentsos-service silentsos
```

## 2. Настроить SilentSOS

Создай `service/data/notify.json` (папка `data/` в git не попадает) и вставь свой токен:

```json
{
  "url": "http://127.0.0.1:8080",
  "topic": "silentsos-alerts",
  "token": "tk_ВСТАВЬ_СВОЙ"
}
```

```bash
chmod 600 ~/Projects/SilentSOS/service/data/notify.json
```

Сервис публикует на `127.0.0.1`, то есть внутри Mac. Вместо файла можно задать
переменные `SILENTSOS_NTFY_URL`, `SILENTSOS_NTFY_TOPIC`, `SILENTSOS_NTFY_TOKEN`
(они важнее файла). Другие ключи файл не принимает.

## 3. Подписаться с телефона

В приложении ntfy: **Settings → Users → Add user**: сервер
`http://MAC_IP:8080`, логин `phone` и его пароль.
Потом **+** (Subscribe to topic): тема `silentsos-alerts`, включи
«Use another server» и укажи `http://MAC_IP:8080`.

- **Android**: с собственным сервером доставка мгновенная, ntfy.sh не участвует.
  Отключи для приложения ntfy экономию батареи, иначе Android может его усыпить.
- **iPhone**: Apple будит приложение только через свои push. Без
  `upstream-base-url` уведомление, по словам документации, может идти часами.
  Если раскомментировать `upstream-base-url: "https://ntfy.sh"` и перезапустить
  контейнер (`docker restart silentsos-ntfy`), сервер на каждую тревогу шлёт на
  ntfy.sh только id сообщения и хеш адреса темы, а текст заменяется на
  «New message». Содержание тревоги туда не уходит, но факт «что-то пришло»
  ntfy.sh увидит. Это твоё решение. Работает ли iOS-приложение с обычным `http://`
  в локальной сети, документация не говорит: проверяем на живом телефоне.

## 4. Проверка одной командой

```bash
cd ~/Projects/SilentSOS/service && .venv/bin/python -m silentsos_service.notify_test
```

Ожидается `OK: HTTP 200 ...` и уведомление «SilentSOS test notification» на
телефоне. `--level critical` проверит максимальный приоритет.
Если `FAILED ... HTTP 401/403`: неверный токен или права (`ntfy access`).
Если `ConnectionRefusedError`: контейнер не запущен (`docker ps`).

Потом обычный запуск сервиса: в логе должно быть
`Phone alerts ON via ntfy: http://127.0.0.1:8080/silentsos-alerts (token set)`.
Подними ладонь на 5 с: на телефон придёт «SilentSOS STANDARD: assistance requested».

## 5. Тревоги вне дома: VPN, не проброс портов

Никогда не открывай порт 8080 в интернет через роутер.
Чтобы получать тревоги вне Wi-Fi, телефон должен попасть в домашнюю сеть по VPN:

- **Tailscale** (проще всего): поставь на Mac и телефон, войди в один аккаунт.
  Трафик идёт напрямую, зашифрован WireGuard; сервер Tailscale видит только,
  какие устройства в сети, но не содержимое. В приложении ntfy вместо
  `MAC_IP` используй адрес Mac в Tailscale (`100.x.y.z` или имя MagicDNS)
  и поменяй `base-url` на тот же адрес. Если iPhone потребует HTTPS,
  у Tailscale есть `tailscale serve` с сертификатом, но имя машины тогда
  попадает в публичные логи сертификатов.
- **WireGuard на роутере** (без третьих сторон): если роутер умеет, телефон
  подключается к дому напрямую. Сложнее в настройке.

## 6. Ограничения

- Mac должен быть включён и не спать, Docker запущен. Спящий Mac = нет тревог.
- ntfy без HTTPS в локальной сети: пароль телефона и токен идут открытым текстом
  по Wi-Fi. Для дома приемлемо, для склада лучше VPN или HTTPS.
- Это уведомление, а не гарантия доставки: телефон может быть без связи.
  Экран оператора остаётся главным местом, где видна тревога.
- Склад с сотрудниками в Италии: камеры, которые могут контролировать работников,
  требуют соглашения с профсоюзом или разрешения Ispettorato del Lavoro
  (ст. 4 Statuto dei Lavoratori) и информирования по GDPR. Это не юридическая
  консультация; проверь до установки там, где работают люди.

## Остановить или удалить

```bash
docker stop silentsos-ntfy
```

```bash
docker rm -f silentsos-ntfy && rm -rf ~/silentsos-ntfy
```

И удали `service/data/notify.json`: сервис снова будет без тревог на телефон.
