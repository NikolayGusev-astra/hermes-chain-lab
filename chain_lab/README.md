# Chain Lab 0.3.0 · cost_aware

Распакуйте каталог `chain_lab` в `plugins` выбранного профиля, предварительно сохранив предыдущую версию вне `plugins`. Выберите `context.engine: chain_lab` и откройте новый чат в новом процессе Hermes. Для отключения выберите `compressor`. Не меняйте движок в ходе операции. Старые сводки можно читать, но исходная глубина слияний до обновления неизвестна. При откате начните новый чат.

[Инструкция](https://github.com/NikolayGusev-astra/hermes-chain-lab/blob/v0.3.0/docs/INSTALL.md) · [Методика проверки](https://github.com/NikolayGusev-astra/hermes-chain-lab/tree/v0.3.0/benchmarks)

Основная политика слияния — `cost_aware`. В Python на экземпляре движка можно выбрать `engine.chain_merge_policy='oldest'` или `engine.chain_merge_policy='cache_aware'`. Общий лимит на одно слияние по умолчанию — 180 секунд. `engine.chain_merge_timeout=None` отключает лимит.

При сжатии `engine.chain_compaction_thinking=False` по умолчанию отключает размышления, `None` наследует настройку провайдера, `True` включает размышления. Переопределение действует только для совместимой модели DeepSeek, если адрес клиента совпадает с адресом из `CHAIN_LAB_THINKING_BASE_URL` или, если переменная не задана, из `$HERMES_HOME/chain_lab_thinking_url`.

## Автор идеи и первоисточники

Спасибо [Pavel Zloi (@EvilFreelancer)](https://github.com/EvilFreelancer) и команде [Coddy](https://github.com/coddy-project/coddy-agent) за идею цепочки сводок и опубликованную методику проверки. [Канал автора](https://t.me/evilfreelancer).

- [Coddy PR #882](https://github.com/coddy-project/coddy-agent/pull/882) — бюджет объединения старых сводок и сохранение истории при сбое.
- [Coddy PR #983](https://github.com/coddy-project/coddy-agent/pull/983) — балансировка по глубине («2048»), общий лимит времени и сравнительный бенчмарк. Эта схема не входит в Chain Lab 0.1.0.

Chain Lab — независимая реализация для [Hermes Agent от Nous Research](https://github.com/NousResearch/hermes-agent). Результаты экспериментов Coddy относятся к Coddy, а не к этому плагину.
