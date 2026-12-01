# Результати в симуляторі

Обидва режими стартують з однакового набору 64 сідів. У кожної партії свій генератор появи плиток, 90% для 2 і 10% для 4. Партія закінчується на першому ході, що утворює 2048, або коли легальних ходів більше немає.

| Профіль | Медіана | Максимум | 50 000 і більше | Фінал із 2048 |
| --- | ---: | ---: | ---: | ---: |
| Одна модель | 45 068 | 47 556 | 0 / 64 | 62 / 64 |
| Дві моделі й симуляції продовжень | 44 450 | 50 584 | 3 / 64 | 36 / 64 |

[Рахунки по кожній партії](results/selfplay.tsv)

## Одна модель

Потрібні Rust 1.87+ і ваги з [v1.0.0](https://github.com/spiowm/2048-solver/releases/tag/v1.0.0).

```bash
mkdir -p .local
curl -fL https://github.com/spiowm/2048-solver/releases/download/v1.0.0/weights.bin \
  -o .local/weights.bin

cargo run --release --locked -- selfplay \
  --games 64 --seed 12345 --depth 3 --threads 3 --nn .local/weights.bin
```

## Двоетапний режим

Друга модель постачається в [v2.0.0](https://github.com/spiowm/2048-solver/releases/tag/v2.0.0). Архів важить близько 121 МіБ. Після розпакування дві моделі займають разом близько 621 МіБ.

```bash
curl -fL https://github.com/spiowm/2048-solver/releases/download/v2.0.0/weights-late.bin.zst \
  -o .local/weights-late.bin.zst
zstd -d .local/weights-late.bin.zst -o .local/weights-late.bin

cargo run --release --locked -- selfplay \
  --games 64 --seed 12345 --depth 3 --threads 3 \
  --nn .local/weights.bin --late-nn .local/weights-late.bin
```

Прапорець `--late-nn` вмикає другу модель разом із налаштуваннями кінцівки, на яких отримано ці результати. Їхній перелік є в `ENDGAME_PROFILE` у [`engine/src/main.rs`](../engine/src/main.rs). Змінна середовища з тією самою назвою має пріоритет, тож окремий параметр можна змінити без правок коду.

Порівняння змінює весь профіль. Воно показує спільний ефект другої моделі, правил кінцівки та додаткових симуляцій. Кількість потоків впливає на час прогону.
