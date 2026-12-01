# Day 1《Scarborough Fair》· 木吉他 + 长笛（不插电）

- 旋律：维基百科 "Scarborough Fair (ballad)" 的 "Version commonly used today"，公版传统曲，D 多利亚升到 E 多利亚
- 歌词：传统歌词（公版），第 1、2 段 + 第 1 段重复；没用 Simon & Garfunkel 的 Canticle 段落
- 速度 92，3/4，64 小节约 2 分 10 秒，最后两小节渐慢到 76
- 结构：前奏（长笛奏最后一句）→ 第 1 段 → 第 2 段 → 间奏（长笛奏前两句）→ 第 1 段 → 尾奏

## 文件

| 文件 | 说明 |
|---|---|
| `score.py` | 生成 `vocal.json`（人声音符 + 每句歌词）、`lead.json`（长笛旋律）、`guitar.mid`（指弹） |
| `mix.py` | 三条单轨 → 试听版，-14 LUFS |
| ACE 工程 | `ACE工程/Day01_ScarboroughFair/Day01_ScarboroughFair/Day01_ScarboroughFair.acep`（不进 git） |
| 试听 | `ACE导出/Day01_ScarboroughFair/Day01_ScarboroughFair_试听.mp3`（不进 git） |

## ACE 工程里的轨道

| 轨道 | 音源 | 说明 |
|---|---|---|
| 0 `Emma` | AI 歌手 Emma（英语母语，标签有 folk / soft） | 102 个音，歌词用 `lyric fill` 按句填，ACE 自动分音节 |
| 1 `木吉他_AGML` | Ample Guitar M Lite（VST3） | `guitar.mid` 导入 |
| 2 `长笛` | AI 长笛 Flute - Magnuson | 原计划口琴，ACE 没有口琴音色，定为长笛，比人声高八度 |

## 重做步骤（acestudio-cli，都加 `--json`）

1. `project new` → `timesig set` 3/4 → `tempo set`（0 处 92，第 63 小节 92 → 第 65 小节 76）
2. `clip create --type sing --track-index 0` → `sound-source load --source singer:58` → `track set-language English`
3. 每句：`note add`（歌词先填 `la`，`language: ENG`）→ `lyric fill --note <这句的音> --text "<整句歌词>"`
4. `import file --path guitar.mid --track-index 1 --with-tempo false` → `sound-source load --source "Ample Guitar M Lite" --format vst3`
5. `clip create --type instrument --track-index 2 --notes <lead.json>` → `sound-source load --source instrument:40`
6. `export audio --scope all-tracks --path ACE导出/Day01_ScarboroughFair/stem.wav --to 132s --bit-depth 24`
7. `.venv/bin/python 抖音/Day01_ScarboroughFair/mix.py`

## 检查结果

- 人声 102 个音用 pyin 测：中位偏差 0.05 半音，没有偏差超过半音的音
