# AutoSpecReduction

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25324073.svg)](https://doi.org/10.5281/zenodo.25324073)

**丽江 2.4 米望远镜 LJT/YFOSC 长缝光谱处理**  
Interactive reduction of long-slit spectra from LJT/YFOSC

[功能介绍](#功能介绍) · [快速开始](#快速开始) · [在线检索](#在线检索) · [English guide](#english-guide) · [Citation](#citation)

AutoSpecReduction 将原始二维 FITS 曝光处理成完成波长和流量定标的一维光谱。程序先给出自动拟合结果，你可以在中文图形界面中检查灯线、谱迹和天空背景，调整参数后重新拟合，也可以返回上一步。

## 功能介绍

| 处理步骤 | 程序和观测者各做什么 |
| --- | --- |
| 数据筛选 | 从本地 FITS 或观测档案中选择目标。程序按狭缝、棱栅、滤镜和探测器读出模式匹配定标帧与标准星，支持单目标多晚或同一晚同配置的多个目标。 |
| CCD 预处理 | 校正过扫描区和偏置，合成归一化平场，剔除宇宙线。可查看合成的偏置和平场，必要时更换定标日期。 |
| 波长定标 | 自动识别 He/Ne 灯线，沿狭缝测量谱线倾斜并拟合二维波长解。可检查拟合残差、修订灯线匹配或换用本地灯谱。 |
| 光谱抽取 | 自动跟踪谱迹、拟合天空背景并做 Horne 最优抽取。一张图里有多条谱迹时，可分别选取并调整抽取孔径和背景区。 |
| 流量定标 | 结合标准星参考表和丽江大气消光曲线拟合仪器响应。可复核响应曲线，调整地球大气吸收带的校正。 |
| 多次曝光 | 同一目标当晚有多次曝光时，可选择是否叠加，检查曝光间的波长偏移，并比较单帧与叠加光谱的信噪比。 |

## 快速开始

建议使用带图形桌面的 macOS 或 Linux 和 64 位 Python 3.11。在线下载使用 Unix 文件锁。下载并解压[项目源码](https://github.com/AstroCabbage/AutoSpecReduction/archive/refs/heads/main.zip)，在含有 `requirements.txt` 的目录打开终端。

### 安装与离线试跑

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m zipfile -e specstand.zip .
python example_offline.py
```

`specstand.zip` 包含 94 张标准星参考表和丽江消光曲线。首次运行前解压一次，确认脚本旁有 `specstand/LJextinct.dat`。程序内置 He/Ne 谱线表。重新打开终端后，在项目目录运行 `source .venv/bin/activate` 即可继续使用。

离线试跑无需账号。看到 `PASS  DemoStar / G3 / Feige98` 表示程序能识别模拟 FITS、匹配定标帧并读取参考表。要体验实际光谱抽取和定标，请使用下面的观测数据。

### 用真实数据试跑

从 [v1.0.0 的 Assets](https://github.com/AstroCabbage/AutoSpecReduction/releases/tag/v1.0.0) 下载 `test_data.zip`，放在项目目录。示例包含 18 帧 G3 观测数据，其中有 10 帧偏置、5 帧平场，以及目标、标准星和灯谱各 1 帧。

```sh
python -m zipfile -e test_data.zip .
python AutoSpecReduction_public.py --local ./test_data
```

在弹出的窗口里依次检查定标帧、灯线拟合和谱迹。选取背景区时，避开邻近天体的谱迹。随后检查标准星响应曲线和大气吸收校正。

### 使用自己的观测数据

将原始二维目标帧、标准星、偏置、平场和对应的灯谱直接放在同一目录下。运行以下命令，点击 **使用本地 FITS 目录** 并选中该目录。读取本地数据无需登录。

```sh
python AutoSpecReduction_public.py
```

## 在线检索

在线模式需要已获授权的账号，以及支持 HTTP Basic 认证和按日期查询的[兼容检索页](#archive-format)。请向管理员确认完整的 HTTPS 地址。若数据站只提供网页登录或 SFTP，请先下载文件，再用本地模式。

1. 在已激活 Python 环境的终端里运行一次下方的 [Bash 或 zsh 函数](#terminal-helper)。每次调用时输入可信的检索地址、账号和密码，密码输入时不显示。
2. 把示例日期和 `TARGET` 换成自己的观测信息，先预览当晚的文件清单。预览只读取归档页面和本地参考表。

```sh
run_ljt --date 20250101 --target "TARGET" --search-days 0 --plan
```

当晚缺少标准星或定标帧时，可去掉 `--search-days 0`，默认向前、向后各查 10 天。初次自动筛选要求科学曝光至少 300 秒，标准星曝光大于 30 秒。

> [!WARNING]
> 新的在线下载会清空脚本旁的 `raw_cache/`。请提前将需要保留的观测文件移到其他目录。

确认清单后，运行 `run_ljt --search-days 0`，填写 **观测日期** 和 **目标名称**，点击 **下载并处理**。若预览时使用了默认搜索范围，直接运行 `run_ljt`。多个日期或多个目标之间用空格分隔。

## English guide

AutoSpecReduction converts raw two-dimensional LJT/YFOSC exposures into wavelength- and flux-calibrated one-dimensional spectra. The Chinese-language GUI lets you inspect automatic fits, change selections and revisit earlier steps.

### Features

- **Frame selection.** Match science exposures, standards and calibration frames by optical setup and detector mode. Process one target across nights or several targets with the same setup on one night.
- **CCD processing.** Inspect the master bias and normalized flat, apply overscan and bias corrections, and reject cosmic rays.
- **Wavelength calibration.** Review He/Ne line identifications and residuals. The pipeline measures line tilt along the slit and fits a two-dimensional wavelength solution.
- **Extraction.** Select one or more traces, adjust apertures and sky regions, and extract spectra with Horne optimal weighting.
- **Flux calibration.** Review the response fitted from the spectrophotometric standard and the Lijiang extinction curve, then refine the telluric correction.
- **Repeated exposures.** Review wavelength shifts before combining same-night exposures of a target. Compare the signal-to-noise ratio of the individual and combined spectra.

### Quick start

Use 64-bit Python 3.11 on a macOS or Linux desktop. Download the [source ZIP](https://github.com/AstroCabbage/AutoSpecReduction/archive/refs/heads/main.zip), extract it and run the [installation commands](#安装与离线试跑) from the directory containing `requirements.txt`. Extract `specstand.zip` once so the script can find the 94 standard-star tables and `specstand/LJextinct.dat`. Reactivate the environment with `source .venv/bin/activate` in each new terminal.

- **Offline check.** The last installation command runs `example_offline.py`. Look for `PASS  DemoStar / G3 / Feige98`. This tests frame matching and reference tables with synthetic FITS headers.
- **Real observations.** Download `test_data.zip` from the [v1.0.0 release assets](https://github.com/AstroCabbage/AutoSpecReduction/releases/tag/v1.0.0). Place it in the project directory and run the [two example commands](#用真实数据试跑) to reduce 18 G3 frames interactively.
- **Your own data.** Put the raw 2D science, standard, bias, flat and arc files directly in one folder. Run `python AutoSpecReduction_public.py` and choose **使用本地 FITS 目录** (use local FITS directory). No login is required for local processing.

### Online search

Use an authorized account and a trusted HTTPS endpoint with HTTP Basic authentication and the [archive format](#archive-format) below. For browser-only logins or SFTP, download the files separately and use local mode.

Run the [terminal helper](#terminal-helper) definition once in Bash or zsh. Replace the date and target in the [preview command](#在线检索). The `--plan` option lists candidate files without downloading FITS. Use `--search-days 0` for one night or omit it to search up to 10 days on either side for missing calibrations and standards. Initial selection requires science exposures of at least 300 s and standards longer than 30 s.

> [!WARNING]
> A new online download clears `raw_cache/` beside the script. Move any observations you need to keep before starting.

Run `run_ljt --search-days 0` for the same night or `run_ljt` for the default search window. Enter **观测日期** (date) and **目标名称** (target), then click **下载并处理** (download and reduce).

## Terminal helper

在项目目录运行。程序没有默认服务器。函数只在子进程中设置登录信息，请勿将密码写入源码或提交到 GitHub。

Run this function in the project directory. Each invocation prompts for the endpoint, username and hidden password. The variables are scoped to a subshell. There is no default server.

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

也可通过环境管理工具设置 `LJT_ARCHIVE_URL`、`LJT_USERNAME` 和 `LJT_PASSWORD`。仅向可信站点发送凭据。

Managed environments can supply the same three variables before starting Python. Use a trusted HTTPS endpoint without credentials or a date in the URL.

## Citation

如在研究中使用本软件，请引用实际使用的版本。GitHub 主页的 **Cite this repository** 可导出 BibTeX 和 APA 引用。

Please cite the version used in your analysis. The [Zenodo record](https://zenodo.org/records/25324073) and [CITATION.cff](CITATION.cff) provide the citation metadata.

> Luo, Xinjie & Li, Luhan (2026). *AutoSpecReduction: Interactive long-slit spectral reduction for LJT/YFOSC* (v1.0.1). Zenodo. [10.5281/zenodo.25324073](https://doi.org/10.5281/zenodo.25324073)

## Archive format

<details>
<summary>自建检索页的字段要求 / Listing format for archive maintainers</summary>

程序发出带 HTTP Basic 认证的 GET 请求，自动附加 `date=YYYYMMDD`。服务器直接返回 HTML 表格，每行至少有 10 个单元格和一个同源 FITS 链接。以下示例展示一帧科学曝光。

The client sends a request such as `GET /observations?date=20250101`. Return a server-rendered HTML table. Each row needs at least ten direct `td` or `th` cells and a same-origin FITS link.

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

| 列 / Column | 字段 / Field | 示例 / Example |
| --- | --- | --- |
| 3 | 曝光开始时间 / ISO start time | `2025-01-01T12:34:56` |
| 4 | 目标名 / OBJECT | `TARGET`, `bias_spec`, `flat_spec` |
| 6 | 曝光时间 / Exposure | `600 s` |
| 7 | 光学配置与灯状态 / FILTER and lamp state | `slit1.8 grism3 mirror_out lamp_off` |
| 8 | 大气质量 / Airmass | `1.15` |
| 9 | 增益 / Gain | `Gain: 1.5` |
| 10 | 读出速度 / Readout speed | `Rdspeed: 100` |

科学目标和标准星使用 `mirror_out lamp_off`。灯谱应包含 `mirror_in` 和实际灯元素标记，如 `lamp_helium_neon`。在线偏置帧的目标名为 `bias_spec`。网页记录应与 FITS 头一致。

Use `mirror_out lamp_off` for science and standards, `mirror_in` with the actual lamp token for arcs, and `bias_spec` as the online bias name. Keep the listing consistent with the FITS headers.

检索页和下载链接的协议、主机和端口须一致。Use the same scheme, host and port for the listing and files. Filenames must match `[A-Za-z0-9_.-]+` and end in `.fits`, `.fit`, `.fts` or one of these suffixes followed by `.fz`.

</details>
