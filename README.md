# AutoSpecReduction

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25324073.svg)](https://doi.org/10.5281/zenodo.25324073)

**LJT / YFOSC 长缝光谱交互式处理** · Interactive long-slit spectroscopy for LJT / YFOSC

[中文指南](#中文指南) · [English guide](#english-guide) · [服务器接口 / Archive format](#archive-format)

## Citation

使用本软件发表研究成果时，请注明实际使用的版本。在 [GitHub 项目主页](https://github.com/AstroCabbage/AutoSpecReduction) 点击 **Cite this repository** 可导出 APA 或 BibTeX 引用。引用旧版时，请核对版本号。

Please cite **Xinjie Luo and Luhan Li**, *AutoSpecReduction: Interactive long-slit spectral reduction for LJT/YFOSC*. Use **Cite this repository** on GitHub to export APA or BibTeX and check that the version matches the one you used. See [CITATION.cff](CITATION.cff) for author details.

## 中文指南

程序可以匹配科学目标、标准星和定标帧，引导你完成光谱抽取、波长定标与流量定标。图形界面使用中文。

| 手上的数据 | 推荐入口 |
| --- | --- |
| 已有原始二维 FITS，或可从共享磁盘读取 | [本地处理](#本地处理)，无需账号 |
| 有支持 HTTP Basic 认证和按日期查询的兼容数据站 | [连接服务器](#连接服务器)，先用 `--plan` 预览 |
| 只有 SFTP、网页登录、网盘或 JSON API | 先通过授权渠道下载完整数据，再使用本地模式。自建站点可参考[接口说明](#archive-format) |

> [!WARNING]
> 新的在线下载会清空脚本旁的 `raw_cache/`。即使后续检索失败，旧缓存也可能已被清除。请把原始数据长期保存在其他目录，并在重新导出前备份 `final_spectra/` 中的同名结果。

### 安装和准备

建议在有图形桌面的 macOS 或 Linux 上使用 64 位 Python 3.11。在线下载使用 Unix 文件锁 `fcntl`。在项目目录中运行以下命令。

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m zipfile -e specstand.zip .
python AutoSpecReduction_public.py --help
```

首次使用前，请在项目根目录解压 `specstand.zip`（上面的命令已包含这一步）。确认 `specstand/LJextinct.dat` 和 `specstand/feige98.dat` 存在，避免多套一层 `specstand/`。如已自行调整定标表，请先备份。重新打开终端后，进入项目目录并再次运行 `source .venv/bin/activate`。

```text
AutoSpecReduction/
├── AutoSpecReduction_public.py
├── CITATION.cff
├── example_offline.py
├── requirements.txt
├── README.md
├── specstand.zip
└── specstand/
    ├── LJextinct.dat
    ├── feige98.dat
    └── ...
```

标准星参考表用于匹配和流量定标，连 `--plan` 也会读取。将原名保留在 `specstand/` 第一层。消光校正需要 `LJextinct.dat`。内置 He/Ne 谱线通常够用，补充灯线时才需要在脚本旁放置 `G3_HeNe.txt`，用空白分隔波长值，单位为 Å。

### 离线试跑

安装依赖后，在项目目录中运行以下命令，无需登录或下载观测数据。

```sh
python example_offline.py
```

预期输出

```text
PASS  DemoStar / G3 / Feige98
Matched 5 synthetic FITS frames, feige98.dat and LJextinct.dat
```

示例在临时目录生成目标、标准星、偏置、平场和灯谱各一帧，检查 FITS 头识别、文件匹配和定标表读取。图像像素均为零，测试不涉及光谱抽取或定标精度。退出时自动清理临时文件，保留现有下载缓存。

### 本地处理

试用真实数据时，可从 [v1.0.0 Release](https://github.com/AstroCabbage/AutoSpecReduction/releases/tag/v1.0.0) 的 **Assets** 下载 `test_data.zip`。将压缩包放到项目根目录，首次解压后运行下面的命令。示例包含 18 帧 G3 数据，处理过程中需要在图形界面确认参数。

```sh
python -m zipfile -e test_data.zip .
python AutoSpecReduction_public.py --local ./test_data
```

把科学目标、标准星、偏置帧、平场和对应的 He/Ne 灯谱放在同一目录的第一层。选择原始二维 FITS，避免混入处理过的一维光谱。将示例路径换成实际目录。

```sh
python AutoSpecReduction_public.py --local "/path/to/raw_FITS"
```

也可以直接运行 `python AutoSpecReduction_public.py`，点击 **使用本地 FITS 目录**。本地读取无需登录。处理过程中主动选择在线查找或更换文件时仍需登录。

### 连接服务器

1. 向管理员确认完整的 **HTTPS 检索页地址**、认证方式和观测数据权限。示例地址为 `https://archive.example.org/observations`，请换成真实地址。程序会自动添加日期参数。地址中不要加入账号、密码或访问令牌。
2. 在已激活环境的 Bash 或 zsh 终端中，运行下方整段函数定义。它只在当前终端中有效，无需改动 Python 文件。
3. 运行下方的预览命令。按提示输入地址、本人获授权的账号和密码。密码不会显示。每次调用结束后，函数设置的环境变量会随子进程退出。

### Terminal helper

适用于 Bash 和 zsh。Run this definition once per terminal session in the project directory.

```bash
run_ljt() (
  unset LJT_ALLOW_HTTP
  printf 'HTTPS archive URL: '
  IFS= read -r LJT_ARCHIVE_URL || exit 1
  case "$LJT_ARCHIVE_URL" in
    https://?*) ;;
    *) printf 'Enter a trusted HTTPS URL.\n' >&2; exit 1 ;;
  esac
  printf 'Username: '
  IFS= read -r LJT_USERNAME || exit 1
  printf 'Password: '
  IFS= read -rs LJT_PASSWORD || exit 1
  printf '\n'
  export LJT_ARCHIVE_URL LJT_USERNAME LJT_PASSWORD
  python AutoSpecReduction_public.py "$@"
)
```

**第一步，预览。** 选一个确定有数据的观测日期，把 `20250101` 和 `TARGET` 替换成实际日期和目标名。建议先只查当晚。

```sh
run_ljt --date 20250101 --target "TARGET" --search-days 0 --plan
```

成功时终端会打印 JSON。检查 `configuration`、`standard`、`standard_date` 和 `files`。预览只读取网页和本地参考表，不下载 FITS，也不清空缓存。当晚缺标准星或定标帧时，去掉 `--search-days 0` 重新预览，默认往前和往后各搜索 10 天，允许范围为 0 到 365 天。

**第二步，下载和处理。** 先备份缓存，再运行下一条命令并重新输入登录信息。在窗口中填写与预览一致的观测日期和目标名称，点击 **下载并处理**。如果预览时限定了当晚，使用 `run_ljt --search-days 0` 保持相同范围。

```sh
run_ljt
```

同一目标可输入多个日期，单晚可输入多个相同光学配置的目标，用空格隔开。若同一目标有多张曝光，请在界面确认是否叠加。预览只列出候选，下载后还会按 FITS 头核验。

**已有运行环境**也可以在启动 Python 前由环境管理工具注入 `LJT_ARCHIVE_URL`、`LJT_USERNAME`、`LJT_PASSWORD`。脚本不会自动读取 `.env`。请勿把凭据写入源码、命令历史、截图或 GitHub Issues。

**程序没有默认服务器。** 在线检索和下载前必须设置 `LJT_ARCHIVE_URL`。地址留空时程序不会连接服务器，仍可使用本地模式。

**只有 HTTP 时**，请先向管理员确认受保护的接入方式，或改用本地模式。脚本默认阻止明文登录。仅在管理员确认传输路径受到保护时，才考虑在独立运行环境中明确设置可信地址及 `LJT_ALLOW_HTTP=1`。这不会加密密码。上面的函数始终只接受 HTTPS。

### 结果与常见问题

| 现象 | 检查方法 |
| --- | --- |
| 401、403 或证书报错 | 确认账号、数据访问权限、站点域名和证书链。需要专网时先接入指定网络。保留证书验证。 |
| 能打开网页却找不到目标 | 核对日期、目标名、表格列顺序及光学配置。默认科学曝光需 ≥ 300 s。仅返回登录页或靠 JavaScript 加载的表格无法解析。 |
| 找不到标准星或存在多个候选 | 初次自动匹配需要曝光 > 30 s、同配置的标准星及相应参考表。检查 `specstand/`，适当扩大搜索范围，或在图形界面手动选择。 |
| 下载链接被拒绝或 FITS 校验失败 | 检查协议、主机、端口以及网页记录和 FITS 头是否一致。可用 **检查数据目录** 核对元数据。 |
| 上次的修正仍然生效 | 检查脚本旁的 `file_corrections.json`。修正会影响后续文件识别，切换数据集时请核对记录。 |

下载清单在缓存对应任务目录的 `selection.json` 中。最终光谱保存在 `final_spectra/`，包含 FITS 和两列 `.dat` 文本（波长、定标流量）。用于科研前，请复核标准星和灯谱的观测日期、谱线拟合残差、抽取孔径、天空背景和流量定标质量。公开日志或预览结果前，请移除本地路径、未公开目标和观测信息。

## English guide

AutoSpecReduction matches LJT / YFOSC science frames with standards and calibrations, then guides you through extraction, wavelength calibration and flux calibration. The graphical interface is in Chinese.

### Install and prepare

Use 64-bit Python 3.11 on a macOS or Linux desktop. Online downloads require Unix file locking via `fcntl`. From the project directory, run the [installation commands](#安装和准备). Reactivate the environment with `source .venv/bin/activate` in each new terminal.

The installation commands extract `specstand.zip` with `python -m zipfile -e specstand.zip .` in the project root. Back up any custom tables before extracting again. Check that `specstand/LJextinct.dat` and `specstand/feige98.dat` exist directly inside the folder. The archive contains 94 standard-star tables and the Lijiang extinction curve. Even a download preview needs the standard-star tables. The built-in He/Ne list can be extended with a whitespace-separated `G3_HeNe.txt` in Å beside the script.

### Offline example

Run `python example_offline.py` from the project directory. Look for `PASS  DemoStar / G3 / Feige98`. No account or observations are required.

The example creates five temporary, zero-filled FITS images for the science target, standard, bias, flat and arc. It checks header parsing, frame selection and reference tables. It skips spectral extraction and calibration accuracy checks. Temporary files are removed automatically and the download cache is untouched.

### Local data

To try the interactive workflow with 18 G3 frames, download `test_data.zip` from the [v1.0.0 release assets](https://github.com/AstroCabbage/AutoSpecReduction/releases/tag/v1.0.0). In the project directory, run `python -m zipfile -e test_data.zip .` followed by `python AutoSpecReduction_public.py --local ./test_data`.

For SFTP, browser-only sign-in, a JSON API or a shared drive, first make the raw files available locally. Put the 2D science exposures, standard, biases, flats and corresponding He/Ne arcs directly in one folder. Replace the example path below.

```sh
python AutoSpecReduction_public.py --local "/path/to/raw_FITS"
```

Alternatively, launch the script and choose **使用本地 FITS 目录** (use local FITS directory). Local processing requires no login. Online replacement searches require credentials.

### Connect to an archive

1. Ask your administrator for a trusted HTTPS listing endpoint with HTTP Basic authentication and the [archive format](#archive-format) below. Confirm access to the observations. Omit credentials and the date from the URL.
2. Paste the [terminal helper](#terminal-helper) into Bash or zsh once. Each call prompts for the URL, username and hidden password, then runs Python in a subshell. The helper accepts HTTPS only.
3. Replace the example date and target with a known observation. Preview one night first.

```sh
run_ljt --date 20250101 --target "TARGET" --search-days 0 --plan
```

Check the JSON fields `configuration`, `standard`, `standard_date` and `files`. A preview reads archive pages and local reference tables without downloading FITS or clearing the cache. Remove `--search-days 0` to search up to 10 days on either side for missing calibrations and standards. The accepted range is 0–365 days.

> [!WARNING]
> A new download clears the entire `raw_cache/` beside the script, even if the subsequent search fails. Back up observations elsewhere. Re-exporting overwrites products with the same name.

4. Run `run_ljt --search-days 0` for the same night or `run_ljt` for the default search window. Enter your credentials again. In the GUI, enter the date under **观测日期**, enter the target under **目标名称**, then click **下载并处理** (download and reduce). Use spaces for multiple nights of one target or multiple targets with the same setup on one night. Confirm any stacking choices in the GUI.

**There is no default archive.** Online searches and downloads require `LJT_ARCHIVE_URL`. With a blank URL, the script makes no archive requests. Local processing remains available.

For a managed environment, inject `LJT_ARCHIVE_URL`, `LJT_USERNAME` and `LJT_PASSWORD` before starting Python. The script does not load `.env` automatically. Plain HTTP is blocked by default. Only consider `LJT_ALLOW_HTTP=1` on a connection your administrator has confirmed is protected, with an explicit trusted endpoint. This override provides no encryption. Keep credentials out of source files, shell history and issue reports.

### Checks and outputs

- **401, 403 or TLS errors**. Check permissions, network access, hostname and certificate chain. Keep certificate verification enabled.
- **No matches**. Check the date, target, page format and setup. Initial selection requires science exposures ≥ 300 s and standards > 30 s. Check the reference tables and try a wider search. Resolve ambiguous choices in the GUI.
- **Header mismatch**. Use **检查数据目录** (inspect data) to compare metadata. Review persisted overrides in `file_corrections.json` when switching datasets.
- **Results**. The download manifest is `selection.json` in the job's cache directory. Find the final FITS spectrum and two-column wavelength and calibrated flux table in `final_spectra/`. Review calibration dates, line residuals, aperture, sky subtraction and flux calibration before scientific use. Remove private paths and unpublished observation details before sharing logs.

## Archive format

**自建服务器接口 / For archive maintainers**

客户端向检索地址发送带 HTTP Basic 认证的 GET 请求，自动附加 `date=YYYYMMDD`。服务器应直接返回 HTML 表格。下例仅展示一条科学曝光，完整预览还需标准星和定标帧。

The client sends an authenticated GET request such as `GET /observations?date=20250101`. Return a server-rendered HTML table. This example shows one science frame. A complete plan also requires a standard and calibration frames.

```html
<table>
  <tr>
    <td>1</td>
    <td><a href="/data/frame001.fits">frame001.fits</a></td>
    <td>2025-01-01T12:34:56</td>
    <td>TARGET</td>
    <td>YFOSC</td>
    <td>600 s</td>
    <td>slit1.8 grism3 mirror_out lamp_off</td>
    <td>1.15</td>
    <td>Gain: 1.5</td>
    <td>Rdspeed: 100</td>
  </tr>
</table>
```

每个 `tr` 至少有 10 个直接子单元格，按位置读取。第 1、2、5 列的文本可自定，行内需有原始 FITS 链接。Each row needs at least 10 direct `td` or `th` cells and a FITS link somewhere in the row. Text in columns 1, 2 and 5 is free-form.

| 列 / Column | 字段 / Field | 示例 / Example |
| --- | --- | --- |
| 3 | 曝光开始时间 / ISO start time | `2025-01-01T12:34:56` |
| 4 | 目标名 / OBJECT | `TARGET`, `bias_spec`, `flat_spec` |
| 6 | 曝光时间 / Exposure in seconds | `600 s` |
| 7 | 光学配置与灯状态 / FILTER and lamp state | `slit1.8 grism3 mirror_out lamp_off` |
| 8 | 大气质量 / Airmass | `1.15` |
| 9 | 增益 / Gain | `Gain: 1.5` |
| 10 | 读出速度 / Readout speed | `Rdspeed: 100` |

科学目标和标准星应包含 `mirror_out lamp_off`，灯谱使用 `mirror_in lamp_helium_neon` 等实际灯标记。在线偏置帧的目标名使用 `bias_spec`。网页配置应与 FITS 头一致。

Use `mirror_out lamp_off` for science and standards, `mirror_in` with the actual arc lamp token such as `lamp_helium_neon` for arcs, and `bias_spec` for online bias frames. Keep the metadata consistent with FITS headers.

下载链接须与检索页使用相同协议、主机和端口。文件名限英文字母、数字、点、下划线及连字符。Use the same scheme, host and port for the listing and files. Filenames must match `[A-Za-z0-9_.-]+` and end in `.fits`, `.fit`, `.fts` or one of these suffixes followed by `.fz`.
