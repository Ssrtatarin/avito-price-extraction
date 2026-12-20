# Обучение нейросетей

`python infer.py` берёт готовые признаки нейросетей из [features/](../features/). Чтобы получить их заново, обучите пять моделей. Каждая пишет вероятности в `features/<имя>_{train,val,test}.npy`, listwise-модели ещё и `features/<имя>_none_*.npy`. После этого снова запустите `python infer.py`.

## Подготовка

Нужны Python 3.10+ и видеокарта NVIDIA, хватит 8 ГБ. Базовые модели скачиваются с Hugging Face при первом запуске.

```bash
pip install -r requirements-gpu.txt
```

Команды запускаются из корня репозитория, исходные `train.csv`, `val.csv` и `test.csv` лежат в `data/`.

## Команды

```bash
# Поточечный кросс-энкодер: окно вокруг суммы и весь диалог с тремя сидами
python -m nn.encoder --context window --name e5_window
python -m nn.encoder --context dialog --name e5_dialog_s42 --seed 42
python -m nn.encoder --context dialog --name e5_dialog_s7 --seed 7
python -m nn.encoder --context dialog --name e5_dialog_s13 --seed 13

# Listwise-энкодер: e5-base с тремя сидами и e5-large
python -m nn.listwise --name e5_listwise_s42 --seed 42
python -m nn.listwise --name e5_listwise_s7 --seed 7
python -m nn.listwise --name e5_listwise_s13 --seed 13
python -m nn.listwise --name e5_large_listwise --model intfloat/multilingual-e5-large --grad_ckpt --freeze_emb

# Qwen2.5-7B-Instruct, QLoRA
python -m nn.qwen --name qwen7b_listwise
```

| Модель | Фолды | Обучение |
| --- | ---: | --- |
| e5-base, окно | 3 | 2 эпохи, lr 3e-5, batch 32, 256 токенов |
| e5-base, диалог | 3 | 3 эпохи, lr 3e-5, batch 16, 512 токенов |
| e5-base, listwise | 3 | 3 эпохи, lr 3e-5 (головы ×20), batch 16, 512 токенов |
| e5-large, listwise | 3 | то же, gradient checkpointing, замороженные эмбеддинги |
| Qwen2.5-7B, listwise | 2 | 4-bit NF4, LoRA r=16 на всех проекциях, lr 1e-4, 1 эпоха, batch 16, 768 токенов |

Дольше всех учится Qwen: на RTX 4060 фолд занимает около 2,9 ч обучения и 1,5 ч предсказаний.

Qwen сохраняет чекпоинт каждые 10 шагов в `weights/`. Если обучение прервалось, повторный запуск той же команды продолжит фолд с последнего чекпоинта. На карте с 80 ГБ добавьте `--bf16 --micro 8`, чтобы учить LoRA без квантования.
