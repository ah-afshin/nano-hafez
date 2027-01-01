# Experiments

## NanoGPT Hafez v1
This experiment is an attempt to carry out a task similar to Andrej Karpathy's nanoGPT experiment trained on the Tiny Shakespeare dataset. It is not intended as an exact reproduction, but as a comparable implementation adapted to the dataset.

### Objective
Train a small character-level GPT on Hafez's poetry and evaluate its ability to learn textual patterns and generate Hafez-style text.

### Setup
Component| Configuration
|---|---|
Dataset| Hafez's ghazals
Dataset split| 90% training / 10% validation
Split unit| Individual poems
Random seed| 418
Tokenizer| Character-level
Model| Decoder-only GPT
Objective| Next-character prediction (cross-entropy)
Optimizer| AdamW
Training iterations| 5,000
Evaluation interval| 250 iterations

### Dataset
The dataset contains 495 poems in total: 445 training poems and 50 validation poems (90/10 ratio), split at the poem level with seed 418. After character-level tokenization this yields 245,330 training tokens and 27,792 validation tokens, with a vocabulary size of 40 characters.

- Dataset configuration: [`configs/dataset.yaml`](../configs/dataset.yaml)
- Dataset manifest: [`metadata/datasets/v0.1.0.json`](../metadata/datasets/v0.1.0.json)

### Key Hyperparameters
Here are some of the key hyperparameters of model configuration and trainig process.

| Component | Setting |
|---|---|
| Architecture | Decoder-only GPT, 6 layers, 6 heads, 384 embedding dimensions (head size 64) |
| Context window | 256 tokens |
| Feed-forward size | 1,536 |
| Dropout | 0.2 (embedding, attention, residual, and feed-forward) |
| Parameter count | 10,735,488 (approximately 10.7M) |
| Optimizer | AdamW, betas (0.9, 0.99), weight decay 0.1 |
| Batch size | 16 |
| Learning rate | 1e-3, linear warmup over 100 iterations, cosine decay to 1e-4 over 5,000 iterations |
| Gradient clipping | 1.0 |
| Evaluation | Every 250 iterations over 50 batches |

The complete training settings are recorded in [`configs/nanogpt.yaml`](../configs/nanogpt.yaml) and the run manifest [`outputs/nanogpt_hafez_v1/run_manifest.json`](../outputs/nanogpt_hafez_v1/run_manifest.json).

### Training Results
The lowest recorded validation loss was 1.7803 at iteration 2,250 (which would be our best checkpoint).

Iteration| Train Loss| Validation Loss
|---|---|---|
250| 2.5273| 2.5143
1,000| 1.8742| 1.9522
1,750| 1.6200| 1.8038
2,250| 1.4464| 1.7803
3,000| 1.1989| 1.8557
4,000| 0.8824| 2.0011
5,000| 0.6972| 2.1366

![Training and validation loss over training iterations](figures/training_loss.png)

*Figure 1: Training and validation loss evaluated every 250 iterations. The best validation loss is marked at iteration 2,250, training loss however, keeps declining.*

![Training loss at every iteration](figures/loss.png)

*Figure 2: Per-iteration training loss (single-batch cross-entropy with dropout active). Unlike the averaged evaluation losses in Figure 1, each point is computed on a single training batch, so the curve is noticeably noisy.*

### Generated Sample

The following sample was generated from the best checkpoint (`outputs/nanogpt_hafez_v1/best_model.pt`, saved at iteration 2,250) using the following command and settings:

- Prompt: `دوش دیدم که ملائک در میخانه زدند`
- Settings: `--max-new-tokens 1000 --temperature 0.9 --top-k 30 --seed 418`

Full output (unedited, including the prompt):

```text
دوش دیدم که ملائک در میخانه زدند
ما را ز سر زلف کردم و دیدم و گرفت
گفتم اندر عقل منی نیز منی بی‌ست
بگفتم ای دل در خرقه منی ساعتم دانند
باد آن راهی که بگفتمش گفتم به بنده آن
نذر از لطف میان پرسم و هفت وفا بر زدند
تا گفتم گفتم این خرمنی ای خویش کنند
مایه کم ابروی مستی برافروزد که بنگیرد
حافظ خود ار نهانی همه در در زوار زدند

این شکایت من که بودم ز در خویش به منت کرد
یکی دماغ می در خم و سوی تو بندند
یاد باده که خورشید جمشید باده نیست
با من و روز خبر که در آیین مجلس را
مشاطه سلیمانی مذهب ز تو شده دراف ای شاه
خون در بتی و گمان هر کسی بیخت که بیخ تو
در زلفش ز میان باد تو را قندی درویش
غمزه ما که ود روی ماه چندین افتاده نیست
بیا که لعل تو یاری در دل زلف تو کیست
حافظ به هوس دل ره تو در کنم خرابات رویم

دلم یک جهان است که عنب خواهد رویش مرو

ساقی از اینت سلطان الله
المجوی حدیث و باج الخصائوال
بود روزه و خلوان و دل ساقی
آهنگ و مرصع الله درویشی
فرتاد در مشاطه بزنم ساقی
و آقچه از چشم تو معتقدار است
و روز مشه روزه و بی قرباز الدام
ای مکان وآن المن کام شامت
روزگارکان غمت الامتحار
ای نظم به ویران دل سباب اللصامة آلی
حق السد مکن که
```

### Observations

- Both training and validation loss decreased during the initial training phase, suggesting that the model learned patterns that generalize beyond the training poems.
- Validation loss reached its lowest recorded value at iteration 2,250 and After that point, training loss continued to decrease while validation loss increased, indicating overfitting.
- Generated samples exhibit recognizable Persian character combinations, word patterns, and some stylistic resemblance to poetry. However, they generally lack coherent meaning and long-range structure.

The best checkpoint was selected based on validation loss rather than the final training iteration.

### Conclusion

This experiment demonstrates that a small character-level Transformer can learn useful statistical patterns from a limited poetry corpus and produce text that resembles its training data at a surface level.

However, the observed overfitting and limited semantic coherence highlight the limitations of training a small model on a relatively small, single-author dataset.

This experiment served primarily as a practical implementation and learning exercise, rather than an attempt to develop a novel language modeling method.
