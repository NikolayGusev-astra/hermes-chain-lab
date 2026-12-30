# Chain Lab 0.2.0 · 2048

Распакуйте каталог `chain_lab` в `plugins` выбранного профиля, предварительно сохранив предыдущую версию вне `plugins`. Выберите `context.engine: chain_lab` и откройте новый чат в новом процессе Hermes. Для отключения выберите `compressor`. Не меняйте движок в ходе операции. Старые сводки можно читать, но исходная глубина слияний до обновления неизвестна. При откате начните новый чат.

[Инструкция](https://github.com/NikolayGusev-astra/hermes-chain-lab/blob/v0.2.0/docs/INSTALL.md) · [Методика проверки](https://github.com/NikolayGusev-astra/hermes-chain-lab/tree/v0.2.0/benchmarks)

## Автор идеи и первоисточники

Спасибо [Pavel Zloi (@EvilFreelancer)](https://github.com/EvilFreelancer) и команде [Coddy](https://github.com/coddy-project/coddy-agent) за идею цепочки сводок и опубликованную методику проверки. [Канал автора](https://t.me/evilfreelancer).

- [Coddy PR #882](https://github.com/coddy-project/coddy-agent/pull/882) — бюджет объединения старых сводок и сохранение истории при сбое.
- [Coddy PR #983](https://github.com/coddy-project/coddy-agent/pull/983) — балансировка по глубине («2048»), общий лимит времени и сравнительный бенчмарк. Эта схема не входит в Chain Lab 0.1.0.

Chain Lab — независимая реализация для [Hermes Agent от Nous Research](https://github.com/NousResearch/hermes-agent). Результаты экспериментов Coddy относятся к Coddy, а не к этому плагину.
