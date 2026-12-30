# Установка и откат Chain Lab

Скачайте `chain_lab-0.3.0.zip` из Releases. Архив исходников GitHub не подходит. Используйте только доверенный ZIP: Hermes запускает код плагина.

## Резервная копия и установка

Закройте чаты и остановите процессы выбранного профиля. Откройте отдельную оболочку Bash в каталоге с архивом. Задайте `HERMES_HOME` явно: для стандартного профиля это `export HERMES_HOME="$HOME/.hermes"`, для другого укажите его собственный каталог. Проверьте путь и прежнее значение `hermes config get context.engine`. Если плагины или настройки общие через символьные ссылки, остановитесь и сначала отделите профиль.

Выполните команды в одной оболочке. Для старой версии замените только имя ZIP. Сохраните напечатанный путь к копии вне `plugins`: в ней могут быть секреты.

```bash
set -eu
archive=chain_lab-0.3.0.zip
root=${HERMES_HOME:?}
target="$root/plugins/chain_lab"
test -d "$root"
for path in "$root/config.yaml" "$root/plugins" "$target"; do test ! -L "$path"; done
backup=$(mktemp -d "$root/chain-backup.XXXXXX")
printf 'Копия: %s\n' "$backup"
unzip -q "$archive" -d "$backup/new"
test -f "$backup/new/chain_lab/plugin.yaml"
test -f "$backup/new/chain_lab/__init__.py"
if test -f "$root/config.yaml"; then cp -p "$root/config.yaml" "$backup/config.yaml"; fi
mkdir -p "$root/plugins"
if test -d "$target"; then mv "$target" "$backup/chain_lab"; fi
touch "$backup/ready"
mv "$backup/new/chain_lab" "$target"
hermes config set context.engine chain_lab
hermes config get context.engine
hermes plugins list
```

## Слияние сводок в 0.3.0

Параметры ниже — атрибуты экземпляра движка в Python, не ключи `config.yaml`. Если создаёте движок в коде, задайте их до первого сжатия.

- Основная политика — `cost_aware`. Чтобы выбирать самую старую подходящую группу, задайте `engine.chain_merge_policy='oldest'`. Чтобы сохранить больше неизменного префикса для кеша, задайте `engine.chain_merge_policy='cache_aware'`.
- По умолчанию на все попытки одного слияния отводится 180 секунд. `engine.chain_merge_timeout=None` отключает общий лимит.
- По умолчанию `engine.chain_compaction_thinking=False` отключает размышления при сжатии только для совместимой модели DeepSeek (`deepseek-*`), если вы явно задали `CHAIN_LAB_THINKING_BASE_URL` в окружении процесса Hermes либо указали URL в `$HERMES_HOME/chain_lab_thinking_url`, и адрес клиента совпадает с настройкой. Переменная имеет приоритет; пустое значение отключает переопределение. Не включайте секреты в URL. `None` наследует настройку провайдера, `True` включает размышления при тех же условиях. В остальных случаях плагин не меняет запрос.

## Как проверить выбор движка

`config get` показывает настройку, а `plugins list` показывает состояние в общем реестре. **`not enabled` допустим**: загрузчик движков читает `context.engine` отдельно, запись в `plugins.enabled` не нужна. Явный запрет в `plugins.disabled` блокирует загрузку. Не снимайте запрет без согласования.

В том же профиле запустите Python из окружения Hermes с доступом к модулям ядра. Проверка для ревизии `35ff9ca8ce7` читает конфигурацию, загружает движок и проверяет выбор при создании агента без запроса к модели:

```bash
python -B - <<'PY'
from hermes_cli.config import load_config_readonly
from plugins.context_engine import configured_engine, load_context_engine
from agent.agent_init import _select_context_engine
cfg = load_config_readonly()
name = configured_engine(cfg)
assert name == 'chain_lab', name
assert load_context_engine(name).name == name
print(_select_context_engine(cfg).name)
PY
```

| Результат | Действие |
|---|---|
| `chain_lab` | Запустите Hermes заново и откройте новый чат. |
| `ModuleNotFoundError` при импорте ядра | Проверьте интерпретатор и добавьте корень исходников Hermes в `PYTHONPATH`. |
| `None` вместо движка или другое имя | Проверьте профиль, `plugins.disabled`, совместимость ядра и путь `plugins/chain_lab/plugin.yaml` без второго `chain_lab`. При неудаче верните копию. |

## Откат

Чтобы переключиться на штатный движок без удаления файлов, выполните `hermes config set context.engine compressor`. Для полного возврата сразу после установки остановите процессы профиля и выполните команды ниже с теми же `root`, `target` и `backup`. Если настройки с тех пор менялись, не заменяйте весь файл: верните только прежний `context.engine` через `hermes config set`.

```bash
test -f "${backup:?}/ready"
test "$root" = "${HERMES_HOME:?}"
test "$target" = "${HERMES_HOME:?}/plugins/chain_lab"
test ! -e "$backup/rejected"
if test -d "$target"; then mv "$target" "$backup/rejected"; fi
if test -d "$backup/chain_lab"; then mv "$backup/chain_lab" "$target"; fi
if test -f "$backup/config.yaml"; then
  cp -p "$backup/config.yaml" "$root/config.yaml"
elif test -f "$root/config.yaml"; then
  mv "$root/config.yaml" "$backup/generated.yaml"
fi
mv "$backup/ready" "$backup/restored"
hermes config get context.engine
```

Сверьте значение с исходным. Без явного выбора Hermes использует `compressor`. После любого отката откройте новый чат в новом процессе: возврат файлов не отменяет сжатие истории.
