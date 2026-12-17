from __future__ import annotations

import os
import re
import sys
import threading
from copy import deepcopy
from itertools import combinations
from collections import Counter, OrderedDict
import pickle
import json
import shutil
from datetime import datetime, timedelta
from urllib.parse import quote, unquote, urljoin, urlsplit
from dataclasses import dataclass, field
from contextlib import contextmanager, nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory

os.environ.setdefault('QT_API','pyqt5')
import numpy as np
import requests
from bs4 import BeautifulSoup
from scipy.ndimage import gaussian_filter1d, median_filter
from bottleneck import move_median
from scipy.signal import find_peaks, peak_widths
from scipy.interpolate import LSQUnivariateSpline
from scipy.optimize import linear_sum_assignment, minimize_scalar
from scipy.sparse import csr_matrix, eye, vstack
from scipy.spatial import KDTree
from astropy import units as u
from astropy.nddata import CCDData, VarianceUncertainty
from astropy.stats import mad_std as _mad_std, sigma_clip
from functools import lru_cache, partial
mad_std=partial(_mad_std,ignore_nan=True)
from astropy.modeling import models, fitting
import ccdproc
from specreduce.extract import HorneExtract
from specreduce.tracing import FlatTrace
from specreduce.tilt_correction import TiltCorrection
from astroscrappy import detect_cosmics
from astropy.io import fits
from PyQt5 import QtWidgets, QtCore, QtGui
from matplotlib.figure import Figure
from matplotlib import font_manager
from matplotlib.widgets import SpanSelector
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT

# ---------- Paths and optional overrides; names/configuration come from FITS. ----------
ROOT = Path(__file__).resolve().parent
METADATA_CORRECTIONS = ROOT / 'file_corrections.json'
RAW_DIR = None  # Use --local for existing FITS files or select a directory in the GUI.
STANDARD_CATALOG_DIR = ROOT / 'specstand'
RAW_CACHE_DIR = ROOT / 'raw_cache'  # Cleared before each new download. Local processing leaves it intact.
STANDARD_SEARCH_DAYS = 10
OUT_DIR = ROOT / 'final_spectra'
SCIENCE_NAME = None  # Optional local target override. Defaults to the FITS OBJECT value.
STANDARD_NAME = None  # Optional local standard override. Defaults to automatic matching.
ARC_LINE_FILE = ROOT / 'G3_HeNe.txt'
EXTINCTION_FILE = ROOT / 'specstand' / 'LJextinct.dat'
GRISM_KEY = None  # Infer the grism from the science FITS header or archive listing.
SPEC_TRIMSEC = '[500:1600,2230:4090]'
BIASSEC_OVERRIDE = '[10:40,*]'  # Overscan row means, first-order Legendre fit, one 3-sigma clipping pass.
EXTRACT_WAVE_RANGE = (3000.,11000.)  # Wavelength limits in Å. Actual coverage depends on the fitted solution.
SCIENCE_EXPTIME_MIN = 300.
STANDARD_EXPTIME_MIN = 30.  # Initial matches must exceed this exposure in seconds. Replacements may be shorter.
STD_AP_HALF_WIDTH, SCI_AP_HALF_WIDTH = 12, 10
AUTO_APERTURE_NSUM = 10
AUTO_APERTURE_FWHM = 1.0  # Half-width in fitted point-source FWHM; common to science and standard.
SKY_INNER, SKY_OUTER_STD, SKY_OUTER_SCI = 22, 65, 70
SKY_APERTURE_MIN_GAP = 5.  # Pixels between either aperture edge and every sky region.
TRACE_STEP, TRACE_DEGREE, TRACE_EDGE_MARGIN = 55, 2, 80
MIN_EXTRACTION_VALID_FRACTION = .95
CLICK_SEARCH_RADIUS, LOCK_HALF_WINDOW = 12, 18
DO_CRME_STANDARD, DO_CRME_SCIENCE = True, True
FLAT_MIN_GOOD, FLAT_MAX_GOOD = .2, 5.
STACK_MAX_SHIFT_PIX = 6.  # Relative to the first exposure; uncertain shifts remain unapplied.
ARC_PEAK_PROM_SIGMA, ARC_MIN_PROMINENCE = 6., 50.
WAVE_FIT_DEGREE, WAVE_MATCH_TOLERANCE, WAVE_MAX_RMS = 3, 12., 1.
ARC_LINE_RESIDUAL_LIMIT = 1.0
# Isolated held-out centroids can be corrupted by a blend or hot pixel.
WAVE_VALIDATION_OUTLIER_LIMIT = 3.0
FNUR_ZERO = 3.68e-20
STANDARD_BANDWIDTH, STANDARD_BANDSEP = 20., 20.
SENSITIVITY_PIECES = 12  # IRAF spline3 order: number of cubic pieces.
TELLURIC_VIEW_RANGE = (6500.,8800.)  # Display only; does not change the fit.
TELLURIC_RANGES = [(6850.,6970.),(7130.,7460.),(7560.,7760.),(8080.,8400.)]
TELLURIC_SCI_CONTINUUM_DEGREE, TELLURIC_FIT_PADDING_A = 2, 35.
TELLURIC_SHIFT_LIMITS_PIX, TELLURIC_SCALE_LIMITS = (-3.,3.), (.2,3.)
TELLURIC_MIN_IMPROVEMENT, TELLURIC_MIN_TRANSMISSION = .015, .15
SENSITIVITY_MASK_RANGES = [(3820,3900),(3950,4055),(4300,4385),(4800,4925),
    (6850,6960),(7150,7350),(7580,7700),(8100,8400)] + TELLURIC_RANGES

ACTIVE_GRISM = None


def configure_grism(grism):
    """Use one reduction path for YFOSC long-slit grisms."""
    global ACTIVE_GRISM
    match = re.fullmatch(r'(?:grism|g)[ _-]*(\d+)', str(grism).strip(), re.I)
    if match is None:
        raise ValueError(f'无法读取棱栅编号：{grism}')
    ACTIVE_GRISM = 'G' + str(int(match[1]))


# ---------- Archive download and FITS selection ----------
BASE_URL = os.environ.get('LJT_ARCHIVE_URL', '').strip()
EXPOSURE_COMBINE_OPTIONS = ('叠加全部曝光','不叠加，选择一张曝光')


def target_key(name):
    return re.sub(r'[^a-z0-9]', '', re.sub(r'^(?:sn|at)[ _-]*(?=\d{4}[a-z])', '', str(name).strip(), flags=re.I).lower())


def parse_target_names(value):
    tokens=str(value).split() if isinstance(value,str) else list(value)
    names=[];seen=set();i=0
    while i<len(tokens):
        name=str(tokens[i]).strip();i+=1
        if name.upper() in {'SN','AT'}:
            if i>=len(tokens) or not re.match(r'\d{4}[a-z]',str(tokens[i]),re.I):
                raise ValueError('SN/AT 前缀后需要目标名，例如 SN2026acxa。多个目标用空格分隔。')
            name+=str(tokens[i]);i+=1
        key=target_key(name)
        if not key:continue
        if key not in seen:seen.add(key);names.append(name)
    if not names:raise ValueError('请输入至少一个目标名称；多个目标用空格分隔。')
    return names


def stacked_science_keys(frames):
    return {key for key,count in Counter(target_key(f.object) for f in frames).items() if count>1}


def select_science_frames(frames,targets,min_exptime,choose=None):
    groups=[]
    for target in parse_target_names(targets):
        same=[f for f in frames if f.kind=='object' and target_key(f.object)==target_key(target)]
        usable=[f for f in same if f.config and f.exptime>=min_exptime]
        if not usable:
            if not same:
                available='、'.join(sorted({f.object for f in frames if f.kind=='object' and f.object})[:20])
                raise ValueError(f'{target} 没有匹配的科学曝光；可见目标：{available or "无"}。')
            if not any(f.config for f in same):raise ValueError(f'{target} 只有定位像/测光像，没有可识别的狭缝和光栅。')
            raise ValueError(f'{target} 的光谱曝光均短于 SCIENCE_EXPTIME_MIN={min_exptime:g} 秒。')
        groups.append(usable)
    common=set(f.config for f in groups[0])
    for group in groups[1:]:common&={f.config for f in group}
    if not common:raise ValueError('这些目标没有共同的狭缝/光栅/滤镜配置，不能共用 perFlat 和标准星，请按配置分批处理。')
    configs=list(dict.fromkeys(f.config for f in groups[0] if f.config in common))
    config=configs[_choose('选择所有目标共同使用的光路配置',[c.label() for c in configs],choose)]
    science=[];names=[]
    for group in groups:
        selected=sorted((f for f in group if f.config==config),key=lambda f:f.start)
        selected=list({str(f.path or f.filename):f for f in selected}.values())
        # Never stack different observing nights from a local directory.
        name=selected[0].object
        dates=sorted({observing_day(f) for f in selected})
        if len(dates)>1:
            day=dates[_choose(f'{name}：选择观测日期',dates,choose)]
            selected=[f for f in selected if observing_day(f)==day]
        if len(selected)>1:
            mode=_choose(f'{name}：找到 {len(selected)} 张同配置曝光，是否叠加？',
                list(EXPOSURE_COMBINE_OPTIONS),choose)
            if mode==1:
                labels=[f'{f.filename} | {f.start:%Y-%m-%d %H:%M:%S} | {f.exptime:g} s' for f in selected]
                selected=[selected[_choose(f'{name}：选择单张曝光',labels,choose)]]
        science.extend(selected);names.append(selected[0].object)
    anchor=science[0]
    if any(not detector_matches(f.detector,anchor.detector) for f in science):
        raise ValueError('这些目标的 CCD 增益、binning 或读出模式不一致，请分批处理。')
    return science,names,config,anchor


def standard_key(name):
    value=str(name).lower().strip().replace('−','-').replace('°','d')
    value=re.sub(r'^m(?=[a-z])','',value)
    match=re.fullmatch(r'(bd|cd)[ _]*([+-]?)[ _]*(\d+)[ d_]+(\d+)',value)
    if match:
        catalog,sign,zone,number=match.groups()
        sign=sign or ('+' if catalog=='bd' else '-')
        return f'{catalog}{sign}{int(zone)}:{int(number)}'
    value=re.sub(r'(?<=\d)d(?=\d)','',value)
    return re.sub(r'[^a-z0-9]','',value)


def catalog_standard_names(catalog):
    """Scan specstand flux tables; strip the m prefix and exclude extinction tables."""
    paths=sorted(Path(catalog).glob('*'),key=lambda p:(not p.stem.lower().startswith('m'),p.name.lower()))
    names=[];seen=set()
    for path in paths:
        if path.suffix.lower()!='.dat' or 'extinct' in path.stem.lower() or path.stem.lower().startswith('lj'):
            continue
        try:
            table=reference_data(path)
            if table.ndim!=2 or table.shape[1]<2 or len(table)<3 or not np.isfinite(table[:,:2]).all():continue
            if np.nanmax(table[:,0])<3000:continue
        except (ValueError,OSError):continue
        name=re.sub(r'^m(?=[a-z])','',path.stem,flags=re.I)
        key=standard_key(name)
        if key not in seen:
            seen.add(key);names.append(name)
    if not names:raise ValueError(f'标准星参考目录中没有可用的流量表：{catalog}')
    return sorted(names,key=str.lower)


@dataclass(frozen=True)
class OpticalConfig:
    slit: str
    grism: str
    optics: tuple[str,...]

    @classmethod
    def parse(cls,text):
        tokens=tuple(t.lower().replace('.','_') for t in re.split(r'[,\s*]+',str(text)) if t)
        optics=tuple(t for t in tokens if not t.startswith(('mirror_','lamp_')))
        slit=next((t for t in optics if re.fullmatch(r'l?slit\d+(?:_\d+)*',t)),None)
        grism=next((re.match(r'grism(\d+)',t,re.I) for t in optics if re.fullmatch(r'grism\d+',t,re.I)),None)
        return cls(slit,f'G{int(grism.group(1))}',optics) if slit and grism else None

    def label(self):
        return f'{self.slit} / {self.grism} / '+','.join(self.optics)


@dataclass
class Frame:
    filename: str
    object: str
    date: str
    start: datetime
    exptime: float
    airmass: float | None
    config: OpticalConfig | None
    detector: tuple[float | None,float | None,str]
    kind: str
    path: Path | None = None
    url: str = ''
    shape: tuple[int,int] | None = None
    lamps: tuple[str,...] = ()
    original_metadata: dict = field(default_factory=dict,repr=False)

    @property
    def mid(self):return self.start+timedelta(seconds=self.exptime/2)


@dataclass
class ReductionInputs:
    raw_dir: Path
    target_name: str
    standard_name: str
    standard_table: Path
    config: OpticalConfig
    science: list[Path]
    standard: Path
    bias: list[Path]
    flat: list[Path]
    science_arcs: dict[str,Path]
    standard_arc: Path
    bias_date: str
    flat_date: str
    stack_targets: tuple[str,...] = ()
    cache_dir: Path | None = field(default=None,init=False)
    default_standard: dict | None = field(default=None, init=False)
    excluded_standards: set = field(default_factory=set, init=False)
    calibration_defaults: dict = field(default_factory=dict,init=False)
    rejected_dates: dict = field(default_factory=dict,init=False)
    standard_lamp_day: str | None = field(default=None,init=False)

    def apply_standard(self, choice):
        if choice.get('restore'):
            self.excluded_standards.clear()
        else:
            self.excluded_standards.add(standard_key(self.standard_name))
        self.standard = Path(choice['path'])
        self.standard_name = choice['name']
        self.standard_table = Path(choice['table'])
        self.standard_arc = Path(choice['arc'])


def as_float(value):
    try:return float(value)
    except (ValueError,TypeError):return None


def detector_matches(first,second):
    for a,b in zip(first[:2],second[:2]):
        if a is not None and b is not None and not np.isclose(a,b,rtol=1e-5,atol=1e-6):return False
    return not(first[2] and second[2] and first[2]!=second[2])


def lamp_elements(configuration):
    """Canonical lamp element tokens; independent of OBJECT and optical config."""
    elements=set()
    for token in re.split(r'[,\s*]+',str(configuration).lower()):
        if token.startswith('lamp_'):
            elements.update(t for t in token[5:].split('_') if t not in {'off','on','none',''})
    return tuple(sorted(elements))


def _kind(name,object_name,configuration,obstype=''):
    tokens=set(re.split(r'[,\s*]+',str(configuration).strip().lower()))
    label=str(object_name).strip().lower()
    obstype=str(obstype).strip().upper()
    if obstype=='BIAS' or label.startswith('bias'):return 'bias'
    if ('lamp_halogen' in tokens or obstype=='LAMPFLAT'
            or label in {'flat','flat_spec','domeflat','skyflat'}):return 'flat'
    if 'mirror_in' in tokens and {'neon','helium'}.intersection(lamp_elements(configuration)):return 'arc'
    if 'mirror_out' in tokens and 'lamp_off' in tokens and label not in {'','n/a','none','unknown'}:return 'object'
    return 'other'


def is_raw_fits(path):
    return str(path).lower().endswith(('.fits','.fit','.fts','.fits.fz','.fit.fz','.fts.fz'))


def file_signature(path):
    """One stat per file; replacing or editing a file invalidates cached reads."""
    path=Path(path).resolve();stat=path.stat()
    return str(path),stat.st_size,stat.st_mtime_ns,stat.st_ctime_ns


@lru_cache(maxsize=256)
def _image_header(signature):
    path=signature[0]
    with fits.open(path,memmap=False) as hdul:
        for hdu in hdul:
            if isinstance(hdu,(fits.PrimaryHDU,fits.ImageHDU,fits.CompImageHDU)) and hdu.header.get('NAXIS')==2:
                return merged_image_header(hdul[0].header,hdu.header),(int(hdu.header['NAXIS2']),int(hdu.header['NAXIS1']))
    raise ValueError(f'文件没有二维 FITS 图像：{Path(path).name}')


def image_header(path):
    header,shape=_image_header(file_signature(path))
    return corrected_header(path,header),shape


def correction_key(path):
    name=Path(path).name.lower().removesuffix('.part').removesuffix('.fz')
    if re.fullmatch(r'.*-yf01-20\d{6}-\d+-[a-z0-9_.-]+\.(?:fits|fit|fts)',name):
        return name
    return str(Path(path).resolve())


@lru_cache(maxsize=4)
def _read_corrections(signature):
    data=json.loads(Path(signature[0]).read_text(encoding='utf-8'))
    if not isinstance(data,dict):raise ValueError('文件修正记录格式错误。')
    return data


def file_corrections():
    return _read_corrections(file_signature(METADATA_CORRECTIONS)) if METADATA_CORRECTIONS.is_file() else {}


def corrected_header(path,header):
    header=header.copy()
    for key,value in file_corrections().get(correction_key(path),{}).items():
        header[key]=value
    return header


def save_file_correction(path,values):
    records=dict(file_corrections())
    key=correction_key(path)
    if values is None:records.pop(key,None)
    else:
        values=dict(values)
        role=values.get('LJTROLE')
        if role not in {'object','arc','bias','flat','other'}:raise ValueError('请选择文件类型。')
        if not str(values.get('OBJECT','')).strip():raise ValueError('请填写目标或定标名称。')
        config=values.get('FILTER','')
        if role in {'object','arc','flat'} and OpticalConfig.parse(config) is None:
            raise ValueError('光路需要包含有效狭缝和棱栅，例如 lslit2_51、grism3。')
        if role=='arc' and not lamp_elements(config):raise ValueError('请在光路中填写实际灯元素，例如 lamp_neon_helium。')
        fits.Header(values)
        records[key]=values
    with TemporaryDirectory(dir=METADATA_CORRECTIONS.parent) as tmp:
        temporary=Path(tmp)/'corrections.json'
        temporary.write_text(json.dumps(records,ensure_ascii=False,indent=2),encoding='utf-8')
        os.replace(temporary,METADATA_CORRECTIONS)
    _read_corrections.cache_clear()


@lru_cache(maxsize=256)
def _reference_data(signature):
    table=np.loadtxt(signature[0])
    if table.ndim==2 and table.shape[1]:table=table[np.argsort(table[:,0])]
    table.setflags(write=False)
    return table


def reference_data(path):
    return _reference_data(file_signature(path))


def object_from_header(header):
    return next((str(header.get(k,'')).strip() for k in ['OBJECT','TARGNAME','OBJNAME']
                 if str(header.get(k,'')).strip().lower() not in {'','n/a','none','unknown'}),'')


def local_frame(path):
    path=Path(path);header,shape=image_header(path)
    object_name=object_from_header(header)
    config_text=header.get('FILTER') or '*'.join(str(header.get(f'FILTER{i}','open')) for i in range(1,8))
    date_text=str(header.get('DATE-OBS','')).replace('Z','+00:00')
    try:start=datetime.fromisoformat(date_text).replace(tzinfo=None)
    except ValueError:
        match=re.search(r'(20\d{6})',path.name)
        if not match:raise ValueError(f'无法读取观测日期：{path.name}')
        start=datetime.strptime(match.group(1),'%Y%m%d')
    detector=(as_float(header.get('GAIN')),as_float(header.get('RDSPEED')),
              ' '.join(str(header.get('CCDSUM','')).replace('x',' ').split()))
    return Frame(path.name,object_name,start.strftime('%Y%m%d'),start,float(header.get('EXPTIME',0)),
        as_float(header.get('AIRMASS')),OpticalConfig.parse(config_text),detector,
        header.get('LJTROLE') or _kind(path.name,object_name,config_text,header.get('OBSTYPE',header.get('IMAGETYP',''))),
        path=path,shape=shape,lamps=lamp_elements(config_text))


def reference_candidates(name,catalog):
    matches=sorted((p for p in Path(catalog).glob('*') if p.suffix.lower()=='.dat' and standard_key(p.stem)==standard_key(name)),
                   key=lambda p:(not p.stem.lower().startswith('m'),p.name.lower()))
    unique=[];arrays=[]
    for path in matches:
        try:
            array=reference_data(path)
            if array.ndim!=2 or array.shape[1]<2:continue
        except (ValueError,OSError):continue
        if not any(array.shape==other.shape and np.array_equal(array,other,equal_nan=True) for other in arrays):
            unique.append(path);arrays.append(array)
    return unique


def _choose(title,options,choose):
    if len(options)==1:return 0
    if not options:raise ValueError(title+'：没有候选')
    if choose is None:raise ValueError(title+'：有多个候选，请用图形入口选择或指定配置。')
    index=choose(title,options)
    if not isinstance(index,int) or not 0<=index<len(options):raise ValueError('选择已取消。')
    return index


def reference_table(name,catalog,choose=None,choose_file=None):
    matches=reference_candidates(name,catalog)
    if matches:
        return matches[_choose(f'为 {name} 选择标准星流量表',[p.name for p in matches],choose)]
    if choose_file is None:raise ValueError(f'{name} 没有唯一匹配的标准星表，请补充 specstand。')
    selected=choose_file(f'为 FITS 标准星 {name} 选择 IRAF 星等表',Path(catalog))
    if not selected:raise ValueError('标准星表选择已取消。')
    return Path(selected)


def observing_day(frame):
    match=re.search(r'yf01-(20\d{6})-\d{4}-',frame.filename)
    return match.group(1) if match else frame.date


def standard_label(frame,include_date=True):
    """Use the observing night, not the post-midnight calendar date."""
    config=', '.join(t for t in frame.config.optics if t!='open') if frame.config else '未知配置'
    fields=[frame.object]
    if include_date:fields.append(datetime.strptime(observing_day(frame),'%Y%m%d').strftime('%Y-%m-%d'))
    return ' | '.join([*fields,config,f'{frame.exptime:g} s'])


def standard_candidates(frames,config,anchor,names,exclude=(),min_exptime=STANDARD_EXPTIME_MIN):
    return [f for f in frames if f.kind=='object' and f.config==config and f.exptime>min_exptime
            and detector_matches(f.detector,anchor.detector) and standard_key(f.object) in names
            and target_key(f.object) not in exclude]


def _nearest_date_set(frames,anchor,date_key=None):
    key=date_key or (lambda f:f.date)
    selected=min({key(f) for f in frames},key=lambda d:(abs((datetime.strptime(d,'%Y%m%d').date()-anchor.date()).days),d))
    return [f for f in frames if key(f)==selected]


def calibration_session(frame):
    """Use Start_Expo as displayed by archive; 16:00 belongs to morning."""
    day=observing_day(frame)
    cutoff=datetime.strptime(day,'%Y%m%d')+timedelta(hours=16)
    return 'night' if frame.start.replace(tzinfo=None)<cutoff else 'morning'


def select_flat_frames(frames, config):
    candidates = [frame for frame in frames if frame.kind == 'flat' and frame.config == config]
    night = [frame for frame in candidates if calibration_session(frame) == 'night']
    return night or candidates


def select_bias_frames(candidates):
    ordered=sorted(candidates,key=lambda f:(f.start,f.filename))
    if len({observing_day(f) for f in ordered})>1:raise ValueError('请选择同一观测日期的 bias。')
    return ordered[-10:]


def _nearest_arc(frames,anchor,target=None):
    """Choose the nearest arc, preferring one tagged with the science target.

    Archive lamp exposures often inherit the target OBJECT while adding
    ``mirror_in/lamp_neon_helium`` to FILTER.  OpticalConfig intentionally
    ignores those lamp tokens, so target matching must be an explicit first
    choice rather than relying on time proximity to a standard-star arc.
    """
    same_night=[f for f in frames if observing_day(f)==observing_day(anchor)]
    candidates=same_night or frames
    if target:
        target_candidates=[f for f in candidates if target_key(f.object)==target_key(target)]
        if target_candidates:candidates=target_candidates
    if not candidates:raise ValueError('没有匹配光路配置的 HeNe 灯谱。')
    return min(candidates,key=lambda f:abs((f.mid-anchor.mid).total_seconds()))


def standard_night_arc(frames,star,reference_arc):
    """Use the standard's own observing night, configuration, detector and lamp species."""
    expected=reference_arc.lamps if reference_arc is not None else ()
    candidates=[f for f in frames if f.kind=='arc' and f.config==star.config
                and observing_day(f)==observing_day(star) and detector_matches(f.detector,star.detector)
                and (not expected or f.lamps==expected)]
    if not candidates:raise ValueError(f'{observing_day(star)} 缺少与标准星匹配的狭缝、棱栅和灯元素配置的灯谱。')
    return min(candidates,key=lambda f:(abs((f.mid-star.mid).total_seconds()),f.filename))


def science_arc_assignments(arcs,science):
    """One lamp per target/night, referenced to its first selected exposure."""
    references={};assigned={}
    for frame in science:
        key=(target_key(frame.object),observing_day(frame))
        if key not in references:references[key]=_nearest_arc(arcs,frame,frame.object)
        assigned[frame.filename]=references[key]
    return assigned


def discover_local(raw_dir,catalog,target=None,standard=None,choose=None,choose_file=None,min_exptime=300.,night=None):
    frames=[local_frame(p) for p in sorted(Path(raw_dir).iterdir()) if p.is_file() and is_raw_fits(p)]
    if not frames:raise ValueError(f'没有 FITS 文件：{raw_dir}')
    full=max((f.shape for f in frames),key=lambda s:s[0]*s[1])
    objects=[f for f in frames if f.shape==full and f.kind=='object' and f.config and f.object]
    references={name:reference_candidates(name,catalog) for name in {f.object for f in objects}}
    if target:targets=parse_target_names(target)
    else:
        names=sorted({target_key(f.object):f.object for f in objects if f.exptime>=min_exptime and not references[f.object]}.values())
        targets=[names[_choose('选择科学目标（多目标请在启动窗口用空格分隔输入）',names,choose)]]
    eligible=[f for f in objects if not night or observing_day(f)==night]
    science,actual_names,config,anchor=select_science_frames(eligible,targets,min_exptime,choose)
    wanted={target_key(name) for name in actual_names}
    compatible=[f for f in frames if f.shape==full and detector_matches(f.detector,anchor.detector)]
    allowed={standard_key(name) for name in catalog_standard_names(catalog)}
    stars=standard_candidates(compatible,config,anchor,{standard_key(standard)} if standard else allowed,
                              () if standard else wanted)
    if not standard:stars=[f for f in stars if references.get(f.object)]
    if not stars:
        unknown=[f for f in compatible if f.kind=='object' and f.config==config
                 and f.exptime>STANDARD_EXPTIME_MIN and target_key(f.object) not in wanted]
        if not unknown:raise StandardNotFound(f'本地没有曝光时长大于 {STANDARD_EXPTIME_MIN:g} s 的同配置标准星。')
        names=sorted({f.object for f in unknown})
        name=names[_choose('specstand 中未匹配到标准星，请手动选择实际观测的标准星',names,choose)]
        stars=[f for f in unknown if f.object==name]
    stars=[f for f in stars if observing_day(f)==observing_day(anchor)] or stars
    star=min(stars,key=lambda f:(abs((f.mid-anchor.mid).total_seconds()),abs((f.airmass or 1)-(anchor.airmass or 1))))
    table=reference_table(star.object,catalog,choose,choose_file)
    bias=[f for f in compatible if f.kind=='bias' and f.object.strip().lower() in {'','bias_spec'}]
    flat=[f for f in compatible if f.kind=='flat' and f.config==config]
    arcs=[f for f in compatible if f.kind=='arc' and f.config==config]
    if not bias or not flat:raise ValueError('缺少 bias_spec 或同光路配置 flat。')
    date=datetime.strptime(observing_day(anchor),'%Y%m%d')
    bias=select_bias_frames(_nearest_date_set(bias,date,observing_day))
    flat=select_flat_frames(_nearest_date_set(flat,date,observing_day),config)
    assigned=science_arc_assignments(arcs,science)
    std_arc=assigned[anchor.filename] if observing_day(star)==observing_day(anchor) else standard_night_arc(arcs,star,assigned[anchor.filename])
    return ReductionInputs(Path(raw_dir),' '.join(actual_names),star.object,table,config,[f.path for f in science],star.path,
        [f.path for f in bias],[f.path for f in flat],{str(f.path):assigned[f.filename].path for f in science},
        std_arc.path,observing_day(bias[0]),observing_day(flat[0]),
        stack_targets=tuple(sorted(stacked_science_keys(science))))


def load_auth():
    username = os.environ.get('LJT_USERNAME', '').strip()
    password = os.environ.get('LJT_PASSWORD', '')
    if not username or not password:
        raise ValueError('在线检索和下载需要设置环境变量 LJT_USERNAME 和 LJT_PASSWORD。'
                         '已有 FITS 文件可选择本地目录或使用 --local。')
    return username, password


def check_archive_url():
    if not BASE_URL:
        raise ValueError('在线检索和下载需要设置 LJT_ARCHIVE_URL。已有 FITS 文件可选择本地目录或使用 --local。')
    url = urlsplit(BASE_URL)
    if not url.hostname or url.username is not None or url.password is not None or url.scheme not in ('https', 'http'):
        raise ValueError('请将 LJT_ARCHIVE_URL 设为观测站提供的完整检索地址，地址中不能包含账号或密码。')
    if url.scheme == 'http' and os.environ.get('LJT_ALLOW_HTTP') != '1':
        raise ValueError('当前检索地址使用明文 HTTP，账号和密码可能被截获。请用 LJT_ARCHIVE_URL 指定观测站提供的 HTTPS 地址。'
                         '如仅支持 HTTP，请先确认观测站认可的网络和接入方式，详见 README.md。')


def nearby_dates(day,radius):
    start=datetime.strptime(day,'%Y%m%d')
    yield day
    for offset in range(1,radius+1):
        yield (start-timedelta(days=offset)).strftime('%Y%m%d')
        yield (start+timedelta(days=offset)).strftime('%Y%m%d')


def parse_archive_page(html,page_url,day):
    frames=[]
    for row in BeautifulSoup(html,'html.parser').find_all('tr'):
        cells=[c.get_text(' ',strip=True) for c in row.find_all(['td','th'],recursive=False)]
        if len(cells)<10:continue
        link=next((a.get('href') for a in row.find_all('a') if is_raw_fits(urlsplit(a.get('href','')).path)),None)
        if not link:continue
        url=urljoin(page_url,link);filename=Path(urlsplit(url).path).name
        if not re.fullmatch(r'[A-Za-z0-9_.-]+',filename) or not is_raw_fits(filename):continue
        try:start=datetime.fromisoformat(cells[2])
        except ValueError:continue
        times=re.findall(r'([\d.]+)\s*s\b',cells[5],re.I)
        gain=re.search(r'Gain:\s*([\d.]+)',cells[8],re.I)
        speed=re.search(r'Rdspeed:\s*([\d.]+)',cells[9],re.I)
        metadata=corrected_header(filename,{'OBJECT':cells[3],'FILTER':cells[6]})
        name,config=metadata['OBJECT'],metadata['FILTER']
        frames.append(Frame(filename,name,day,start,float(times[-1]) if times else 0.,as_float(cells[7]),
            OpticalConfig.parse(config),(float(gain.group(1)) if gain else None,float(speed.group(1)) if speed else None,''),
            metadata.get('LJTROLE') or _kind(filename,name,config),url=url,lamps=lamp_elements(config),
            original_metadata=dict(OBJECT=cells[3],FILTER=cells[6],LJTROLE=_kind(filename,cells[3],cells[6]))))
    return frames


class Archive:
    def __init__(self,auth=None,status=None):
        from requests.adapters import HTTPAdapter
        from urllib3.util.retry import Retry
        check_archive_url()
        credentials = auth or load_auth()
        self.session = requests.Session()
        self.session.auth = credentials
        retry=Retry(total=2,connect=2,read=1,backoff_factor=.4,status_forcelist=[429,500,502,503,504],allowed_methods=['GET'])
        self.session.mount(urlsplit(BASE_URL).scheme+'://', HTTPAdapter(max_retries=retry))
        self.session.headers['User-Agent']='Mozilla/5.0 LJT-spectral-reduction'
        self.cache={};self.status=status or (lambda text:None)

    def _url(self,url):
        expected,actual=urlsplit(BASE_URL),urlsplit(url)
        if actual.username or actual.password or (actual.scheme,actual.hostname,actual.port)!=(expected.scheme,expected.hostname,expected.port):
            raise ValueError('下载链接不属于已配置的观测数据站点。')
        return url

    def page(self,day):
        if day in self.cache:return self.cache[day]
        datetime.strptime(day,'%Y%m%d')
        response=self.session.get(BASE_URL,params={'date':day},timeout=(10,20))
        if response.status_code in (401,403):raise PermissionError('观测站登录失败，请检查下载账号。')
        if response.status_code==404:self.cache[day]=[];return []
        if response.status_code>=500:
            self.status(f'{day} 页面暂不可用（HTTP {response.status_code}），跳过该日期。')
            self.cache[day]=[];return []
        response.raise_for_status();self._url(response.url)
        self.cache[day]=parse_archive_page(response.content,response.url,day)
        return self.cache[day]

    def download(self,frame,directory):
        directory=Path(directory);directory.mkdir(parents=True,exist_ok=True)
        destination=directory/frame.filename
        if destination.exists():
            local=local_frame(destination)
            self._verify(frame,local)
            self.status(f'复用：{destination.name}')
            return local
        partial=destination.with_name(destination.name+'.part')
        attempts=3
        transient=(requests.exceptions.ConnectionError,requests.exceptions.Timeout,
                   requests.exceptions.ChunkedEncodingError,requests.exceptions.ContentDecodingError)
        for attempt in range(1,attempts+1):
            self.status(f'下载：{frame.filename}' if attempt==1 else f'下载重试 {attempt}/{attempts}：{frame.filename}')
            try:
                # Stream failures require a fresh download of the entire file.
                with self.session.get(self._url(frame.url),stream=True,timeout=(10,60)) as response:
                    response.raise_for_status();self._url(response.url)
                    total=int(response.headers.get('Content-Length',0));written=0
                    with partial.open('wb') as output:
                        for chunk in response.iter_content(64*1024):
                            if chunk:
                                output.write(chunk);written+=len(chunk)
                                self.status(f'下载 {frame.filename}：{written/1048576:.1f} MB'+(f' / {total/1048576:.1f} MB' if total else ''))
                    if not written or (total and written!=total):
                        raise requests.exceptions.ChunkedEncodingError('下载文件长度不完整。')
                # FITS validation errors are permanent.
                local=local_frame(partial)
                self._verify(frame,local)
                partial.replace(destination);local.path=destination;local.filename=destination.name
                return local
            except transient:
                if attempt==attempts:
                    raise RuntimeError(f'{frame.filename} 下载失败（已尝试 {attempts} 次）：观测站读取超时或连接中断，请稍后重试。') from None
                import time
                self.status(f'网络传输中断，准备重试 {attempt+1}/{attempts}：{frame.filename}')
                time.sleep(attempt)
            finally:
                if partial.exists():partial.unlink()

    @staticmethod
    def _verify(remote,local):
        if remote.kind!=local.kind:
            raise ValueError(f'下载类型与 FITS 头不一致：{remote.filename}')
        if remote.config!=local.config or not detector_matches(remote.detector,local.detector):
            raise ValueError(f'下载后 FITS 狭缝/光栅/探测器模式不一致：{remote.filename}')
        if remote.kind=='arc' and remote.lamps and remote.lamps!=local.lamps:
            raise ValueError(f'下载后 FITS 灯元素与页面不一致：{remote.filename}')
        if remote.kind=='object' and standard_key(remote.object)!=standard_key(local.object):
            transient_name=re.fullmatch(r'(?:(?:sn|at)[ _-]*)?\d{4}[a-z]+',remote.object.strip(),re.I)
            if not(transient_name and target_key(remote.object)==target_key(local.object)):
                raise ValueError(f'下载后的 OBJECT 与页面不一致：{remote.filename}')
        if abs((remote.start-local.start).total_seconds())>2:
            raise ValueError(f'下载后的 DATE-OBS 与页面不一致：{remote.filename}')


def clear_download_cache(directory):
    """Empty the dedicated raw cache before a new download; never follow symlinks."""
    directory=Path(directory)
    if directory.is_symlink():raise ValueError('原始下载目录不能是符号链接。')
    directory.mkdir(parents=True,exist_ok=True)
    for entry in directory.iterdir():
        if entry.is_dir() and not entry.is_symlink():shutil.rmtree(entry)
        else:entry.unlink()


@contextmanager
def download_workspace(directory,clear=True):
    """One shared raw folder, held exclusively through download and reduction.

    Clear all previous contents, including Zero/perFlat, once before downloading.
    Keep this task's files on success, cancellation and failure. Local-input mode
    does not enter this workspace and does not clear the raw cache.
    """
    import fcntl
    directory=Path(directory)
    directory.parent.mkdir(parents=True,exist_ok=True)
    with (directory.parent/('.'+directory.name+'.lock')).open('a') as lock:
        try:fcntl.flock(lock.fileno(),fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('上一个下载/处理任务仍在使用共享目录，请先完成或退出上一个任务。') from None
        try:
            if clear:clear_download_cache(directory)
            yield directory
        finally:
            fcntl.flock(lock.fileno(),fcntl.LOCK_UN)


class StandardNotFound(ValueError):
    pass


def standard_search_dates(day,radius):
    start=datetime.strptime(day,'%Y%m%d')
    yield day
    for offset in range(1,radius+1):yield (start-timedelta(days=offset)).strftime('%Y%m%d')
    for offset in range(1,radius+1):yield (start+timedelta(days=offset)).strftime('%Y%m%d')


def download_inputs(day,target,catalog,cache_root,choose=None,status=None,radius=10,archive=None,
                    min_exptime=300.,dry_run=False,standard_resolver=None,choose_file=None):
    datetime.strptime(day,'%Y%m%d')
    if not 0<=radius<=365:raise ValueError('搜索范围需为 0–365 天。')
    targets=parse_target_names(target)
    target_keys={target_key(name) for name in targets}
    wanted={standard_key(name) for name in catalog_standard_names(catalog)}
    archive=archive or Archive(status=status)
    archive.status(f'读取目标观测文件：{day}')
    page=archive.page(day)
    selection_choose=choose
    if dry_run and choose is None:
        def selection_choose(title,options):
            if tuple(options)==EXPOSURE_COMBINE_OPTIONS:return 0  # List all candidates; no GUI/decision in --plan.
            raise ValueError(title+'：有多个候选，请用图形入口选择或指定配置。')
    science,actual_names,config,anchor=select_science_frames(page,targets,min_exptime,selection_choose)
    archive.status(f'目标配置：{config.label()}')
    def compatible(frames):return [f for f in frames if detector_matches(f.detector,anchor.detector)]
    current=compatible(page)
    candidates=[f for f in current if f.kind=='bias' and f.object.strip().lower()=='bias_spec']
    bias=select_bias_frames(candidates)
    flats=select_flat_frames(current,config)
    all_arcs=[f for f in current if f.kind=='arc' and f.config==config]
    searched=set();star=None;manual=False
    while star is None:
        for date in standard_search_dates(day,radius):
            if date in searched:continue
            archive.status(f'在临近日期寻找标准星文件：{date}')
            frames=compatible(archive.page(date));searched.add(date)
            stars=standard_candidates(frames,config,anchor,wanted,target_keys)
            stars.sort(key=lambda f:(abs((f.mid-anchor.mid).total_seconds()),abs((f.airmass or 1)-(anchor.airmass or 1))))
            for candidate in stars:
                if observing_day(candidate)!=observing_day(anchor):
                    try:standard_night_arc(frames,candidate,all_arcs[0] if all_arcs else None)
                    except ValueError:continue
                star=candidate;break
            if star is not None:break
        if star is not None:break
        message=f'观测日期前后{radius}天未找到曝光时长大于 {STANDARD_EXPTIME_MIN:g} s 的匹配标准星，是否扩大搜索范围或者手动上传标准星文件？'
        if standard_resolver is None:raise StandardNotFound(message)
        decision=standard_resolver(day,radius)
        if isinstance(decision,int) and not isinstance(decision,bool):
            if not radius<decision<=365:raise ValueError('扩大的搜索范围必须大于当前范围，且不超过365天。')
            radius=decision;continue
        if not decision:raise StandardNotFound('标准星选择已取消。')
        star=local_frame(Path(decision));manual=True
        if not star.object:raise ValueError('手动标准星 FITS 头缺少有效 OBJECT，请补充标准星名称。')
        if star.kind in {'bias','flat','arc'} or star.exptime<=0:raise ValueError('请选择标准星原始二维科学曝光，而非定标灯或已抽取的一维光谱。')
        if star.config!=config or not detector_matches(star.detector,anchor.detector):
            raise ValueError('手动标准星与目标的狭缝/光栅/滤镜或探测器模式不匹配。')
    table=reference_table(star.object,catalog,choose,choose_file)
    # Missing target calibration has its own label and bounded search, independent of the star search.
    if not (bias and flats and all_arcs):
        for date in nearby_dates(day,radius):
            if date==day:continue
            archive.status(f'寻找缺少的 bias、平场或目标灯谱：{date}')
            frames=archive.page(date);current=compatible(frames)
            if not bias:
                bias=select_bias_frames([f for f in current if f.kind=='bias' and f.object.strip().lower()=='bias_spec'])
            if not flats:flats=select_flat_frames(current,config)
            if not all_arcs:all_arcs=[f for f in current if f.kind=='arc' and f.config==config]
            if bias and flats and all_arcs:break
    if not bias or not flats:raise ValueError('附近日期没有找到 bias_spec 或同配置 flat。')
    selected_arcs=science_arc_assignments(all_arcs,science)
    reference_arc=selected_arcs[science[0].filename]
    std_arc=reference_arc if observing_day(star)==observing_day(anchor) else standard_night_arc(compatible(archive.page(observing_day(star))),star,reference_arc)
    selected={f.filename:f for f in science+bias+flats+([] if manual else [star])+list(selected_arcs.values())+[std_arc]}
    if dry_run:
        return {'target':' '.join(actual_names),'targets':actual_names,'stack_targets':sorted(stacked_science_keys(science)),
            'stack_decision':'pending_confirmation' if choose is None and stacked_science_keys(science) else 'confirmed',
            'science_exposures':{name:sum(target_key(f.object)==target_key(name) for f in science) for name in actual_names},
            'date':day,'configuration':config.label(),'standard':star.object,
            'standard_date':observing_day(star),'standard_exptime':star.exptime,'standard_configuration':star.config.label(),
            'standard_arc':std_arc.filename,'standard_arc_date':observing_day(std_arc),'standard_table':str(table),'standard_source':str(star.path) if manual else 'archive',
            'bias_date':bias[0].date,'flat_date':flats[0].date,'bias_selection':'last_up_to_10_of_observing_date',
            'files':[{'name':f.filename,'role':f.kind,'date':f.date} for f in selected.values()]}
    folder=Path(cache_root)
    archive.status(f'标准星：{standard_label(star)} → {table.name}')
    downloaded={name:archive.download(frame,folder) for name,frame in selected.items()}
    actual_science=downloaded[science[0].filename]
    actual_star=star if manual else downloaded[star.filename]
    if not manual and not actual_star.exptime>STANDARD_EXPTIME_MIN:
        raise ValueError(f'标准星 FITS 实际曝光时长必须大于 {STANDARD_EXPTIME_MIN:g} s。')
    for frame in list(downloaded.values())+([actual_star] if manual else []):
        if frame.shape!=actual_science.shape or not detector_matches(frame.detector,actual_science.detector):
            raise ValueError(f'FITS 图像尺寸、binning 或读出模式不匹配：{frame.filename}；该文件 {frame.shape}，目标 {actual_science.shape}')
    manifest={'target':' '.join(actual_names),'targets':actual_names,'stack_targets':sorted(stacked_science_keys(science)),
        'date':day,'standard':actual_star.object,'standard_path':str(actual_star.path),'standard_arc':str(downloaded[std_arc.filename].path),
        'standard_date':observing_day(actual_star),'standard_exptime':actual_star.exptime,'standard_configuration':actual_star.config.label(),
        'standard_table':str(table),'configuration':config.label(),
        'files':{name:{'role':frame.kind,'object':frame.object,'date':frame.date,'path':str(downloaded[name].path)} for name,frame in selected.items()}}
    (folder/'selection.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
    print(f'原始数据下载完成：共 {len(downloaded)} 个文件，校验通过。',flush=True)
    return ReductionInputs(folder,' '.join(actual_names),actual_star.object,table,config,
        [downloaded[f.filename].path for f in science],actual_star.path,[downloaded[f.filename].path for f in bias],
        [downloaded[f.filename].path for f in flats],
        {str(downloaded[f.filename].path):downloaded[selected_arcs[f.filename].filename].path for f in science},
        downloaded[std_arc.filename].path,bias[0].date,flats[0].date,
        stack_targets=tuple(sorted(stacked_science_keys(science))))


# ---------- Spectral reduction ----------
@dataclass
class FileInfo:
    path: Path
    object: str
    exptime: float
    date_obs: str

def merged_image_header(primary,image_header):
    """Image-extension metadata takes precedence; retain primary observation cards too."""
    header=primary.copy()
    if image_header is primary:return header
    for card in image_header.cards:
        if card.keyword in ('HISTORY','COMMENT',''):header.append(card)
        else:header[card.keyword]=(card.value,card.comment)
    return header


def read_image(path: Path) -> tuple[np.ndarray, fits.Header]:
    with fits.open(path, memmap=False) as hdul:
        idx=next((i for i,hdu in enumerate(hdul)
            if isinstance(hdu,(fits.PrimaryHDU,fits.ImageHDU,fits.CompImageHDU)) and hdu.header.get('NAXIS',0)>0),None)
        if idx is None:raise ValueError(f'没有图像数据：{Path(path).name}')
        # Capture headers before accessing scaled data, which can mutate BSCALE/BZERO/BITPIX cards.
        header=merged_image_header(hdul[0].header,hdul[idx].header) if idx else hdul[0].header.copy()
        data=hdul[idx].data.astype(np.float32)
    return data,corrected_header(path,header)


def get_info(path: Path) -> FileInfo:
    header, _ = image_header(path)
    return FileInfo(path, object_from_header(header), float(header.get('EXPTIME', np.nan)),
                    str(header.get('DATE-OBS', '')))

def parse_iraf_section(section: str, shape=None) -> tuple[slice, slice, tuple[int, int, int, int]]:
    fields=section.replace(' ','').strip('[]').split(',')
    if len(fields)!=2:raise ValueError(f'Cannot parse FITS section: {section!r}')
    bounds=[]
    for axis,field in enumerate(fields):
        if field=='*' and shape is not None:lo,hi=1,shape[1-axis]
        else:
            match=re.fullmatch(r'(\d+):(\d+)',field)
            if not match:raise ValueError(f'Cannot parse FITS section: {section!r}')
            lo,hi=map(int,match.groups())
        if lo<1 or hi<lo or (shape is not None and hi>shape[1-axis]):
            raise ValueError(f'FITS section outside image: {section!r}')
        bounds.extend((lo,hi))
    x1,x2,y1,y2=bounds
    return slice(y1-1,y2),slice(x1-1,x2),(x1,x2,y1,y2)


def safe_percentiles(image: np.ndarray, q=(1, 99)):
    finite = np.asarray(image)[np.isfinite(image)]
    if finite.size == 0:
        return (0.0, 1.0)
    (lo, hi) = np.percentile(finite, q)
    if not np.isfinite(lo) or not np.isfinite(hi) or hi <= lo:
        med = np.median(finite)
        sig = mad_std(finite) or 1.0
        (lo, hi) = (med - 3 * sig, med + 3 * sig)
    return (float(lo), float(hi))

def overscan_curve(data,bias_tuple,fit_rows=None):
    x1,x2,y1,y2=bias_tuple
    rows=fit_rows if fit_rows is not None else slice(y1-1,y2)
    values=np.mean(np.asarray(data[rows,x1-1:x2],float),axis=1)
    clipped=sigma_clip(values,sigma=3,maxiters=1,cenfunc='mean',stdfunc='std')
    if clipped.count()==0:raise ValueError('Overscan 没有有效像素。')
    return np.full(data.shape[0],float(clipped.mean()))


def overscan_subtract_trim(path: Path, trim_section: str, bias_section: str | None=None):
    data,header=read_image(path)
    bias_section=BIASSEC_OVERRIDE or header.get('BIASSEC') or bias_section
    if not bias_section:raise ValueError(f'{Path(path).name} 缺少 BIASSEC。')
    _,_,bias_tuple=parse_iraf_section(bias_section,data.shape)
    trim_y,trim_x,_=parse_iraf_section(trim_section,data.shape)
    curve=overscan_curve(data,bias_tuple,trim_y)
    trimmed=(data[trim_y,trim_x].astype(float)-curve[trim_y,None]).astype(np.float32)
    header['OVSCSEC']=bias_section;header['OVSCFUNC']='legendre';header['OVSCORD']=1
    header['OVSCMEAN']=float(curve[0])
    header['HISTORY']=f'IRAF ccdproc overscan: {bias_section}; row means over trim rows; constant fit, one 3-sigma rejection.'
    header['HISTORY']=f'trimmed with SPEC_TRIMSEC={trim_section}'
    return trimmed,header,curve


def sigma_clipped_mean(stack,sigma=4.,min_keep=2):
    combined=ccdproc.Combiner([CCDData(frame,unit=u.adu,mask=~np.isfinite(frame)) for frame in stack],dtype=np.float32)
    combined.sigma_clipping(low_thresh=sigma,high_thresh=sigma,func='median',dev_func='mad_std')
    sparse=np.count_nonzero(~combined.data_arr.mask,axis=0)<min_keep
    combined.data_arr.mask[:,sparse]=~np.isfinite(stack[:,sparse])
    return combined.average_combine().data.astype(np.float32,copy=False)

def robust_smooth_1d(profile: np.ndarray, median_size: int, gaussian_sigma: float) -> np.ndarray:
    profile = np.asarray(profile, dtype=float)
    finite = np.isfinite(profile)
    fill = np.nanmedian(profile[finite]) if finite.any() else 1.0
    y = np.where(finite, profile, fill)
    median_size = int(median_size)
    if median_size % 2 == 0:
        median_size += 1
    median_size = max(3, median_size)
    smoothed = median_filter(y, size=median_size, mode='nearest')
    smoothed = gaussian_filter1d(smoothed, sigma=gaussian_sigma, mode='nearest')
    good = np.isfinite(smoothed) & (smoothed > 0)
    fallback = np.nanmedian(smoothed[good]) if good.any() else 1.0
    return np.where(good, smoothed, fallback)

def clean_name(text: str) -> str:
    text = re.sub('[^A-Za-z0-9_.-]+', '_', str(text)).strip('_')
    return text or 'object'

def product_base(info: FileInfo) -> str:
    stem = info.path.name.replace('.fits.fz', '').replace('.fits', '')
    return f'{clean_name(info.object)}_{stem}'

def measure_trace(image: np.ndarray, x_guess: int | None, step: int, half_window: int, degree: int, edge_margin: int=0, prepared=None):
    (ny, nx) = image.shape
    prepared = prepare_trace_data(image, step) if prepared is None else prepared
    if prepared['source_id'] != id(image) or prepared['step'] != step:
        raise ValueError('Trace cache does not match the input image or trace step.')
    profile = prepared['profile']
    if x_guess is None:
        search_profile = profile.copy()
        margin = min(max(int(edge_margin), 0), max(nx // 2 - 1, 0))
        if margin > 0:
            search_profile[:margin] = np.nan
            search_profile[-margin:] = np.nan
        if not np.isfinite(search_profile).any():
            search_profile = profile
        x_guess = int(np.nanargmax(search_profile))
    (sample_y, sample_x) = ([], [])
    for (y0, collapsed) in prepared['strips']:
        lo = max(0, int(x_guess - half_window))
        hi = min(nx, int(x_guess + half_window + 1))
        smoothed = gaussian_filter1d(collapsed[lo:hi], sigma=2, mode='nearest')
        if not np.isfinite(smoothed).any():
            continue
        peak = int(np.nanargmax(smoothed)) + lo
        (wlo, whi) = (max(lo, peak - 7), min(hi, peak + 8))
        xx = np.arange(wlo, whi, dtype=float)
        yy = np.maximum(collapsed[wlo:whi] - np.nanmedian(collapsed), 0)
        center = float(np.sum(xx * yy) / np.sum(yy)) if yy.sum() > 0 else float(peak)
        if abs(center - x_guess) < half_window:
            sample_y.append(float(y0))
            sample_x.append(center)
    sample_y = np.array(sample_y)
    sample_x = np.array(sample_x)
    if len(sample_x) < degree + 3:
        raise RuntimeError('Not enough trace points. Try STD_X_GUESS/SCI_X_GUESS or a wider trace window.')
    fit=fitting.FittingWithOutlierRemoval(fitting.LinearLSQFitter(),sigma_clip,niter=6,
        sigma=3,stdfunc=lambda residual,axis=None:np.maximum(mad_std(residual,axis=axis),2.5/3))
    model,rejected=fit(models.Polynomial1D(degree),sample_y,sample_x)
    trace_fit_mask=~np.asarray(rejected,bool);coef=model.parameters[::-1]
    if trace_fit_mask.sum()<degree+3:raise ValueError('有效追迹点不足，请扩大追迹范围。')
    ygrid = np.arange(ny, dtype=float)
    xgrid = np.polyval(coef, ygrid)
    rms = float(np.sqrt(np.mean((sample_x[trace_fit_mask] - np.polyval(coef, sample_y[trace_fit_mask])) ** 2)))
    return {'coef': coef, 'x': xgrid, 'y': ygrid, 'x0': int(round(x_guess)), 'sample_x': sample_x, 'sample_y': sample_y, 'mask': trace_fit_mask, 'rms': rms, 'profile': profile}

def parse_sky_regions(text):
    regions=[]
    for part in str(text).replace('，',',').split(','):
        if not part.strip():continue
        fields=part.strip().split(':')
        if len(fields)!=2:raise ValueError('背景区格式应为 -70:-22,22:70，坐标为相对谱迹中心的像素偏移。')
        try:lo,hi=map(float,fields)
        except ValueError:raise ValueError('背景范围必须是数值。') from None
        if not np.isfinite([lo,hi]).all() or lo>=hi:raise ValueError('每段背景需要有限的起点<终点。')
        regions.append((lo,hi))
    if not regions:raise ValueError('请至少选择一段背景范围。')
    merged=[]
    for lo,hi in sorted(regions):
        if merged and lo<=merged[-1][1]:merged[-1]=(merged[-1][0],max(hi,merged[-1][1]))
        else:merged.append((lo,hi))
    return merged


def sky_region_mask(offset,regions):
    mask=np.zeros(np.shape(offset),dtype=bool)
    for lo,hi in regions:mask|=(offset>=lo)&(offset<=hi)
    return mask


class ApertureHorneExtract(HorneExtract):
    """Retain the library profile so aperture normalization and sky covariance use its weights."""
    def _fit_gaussian_spatial_profile(self,*args,**kwargs):
        self.profile_model=super()._fit_gaussian_spatial_profile(*args,**kwargs)
        return self.profile_model

    def _fit_spatial_profile(self,*args,**kwargs):
        model=super()._fit_spatial_profile(*args,**kwargs)
        return lambda *x,**kw:np.maximum(model(*x,**kw),0.)


def extraction_samples(image,trace,ap,regions,variance=None,mask=None):
    """Gather native pixels along the trace; propagate the fitted linear sky covariance."""
    validate_sky_gap(ap,regions)
    data=np.asarray(image,float);ny,nx=data.shape;centers=np.asarray(trace['x'],float)
    lower,upper=aperture_limits(ap)
    half=int(np.ceil(max(-lower,upper)))+1;columns=np.floor(centers).astype(int)[:,None]+np.arange(2*half+1)-half
    offset=columns-centers[:,None];valid=(offset>=lower)&(offset<=upper)&(columns>=0)&(columns<nx)
    columns=np.clip(columns,0,nx-1);rows=np.arange(ny)[:,None]
    x=np.arange(nx)[None,:]-centers[:,None]
    sky=sky_region_mask(x,regions)&np.isfinite(data)
    if mask is not None:sky&=~mask;valid&=~mask[rows,columns]
    n=sky.sum(axis=1)
    if np.any(n<10):raise ValueError('每行至少需要10个有效背景像素。')
    xm=np.sum(np.where(sky,x,0),axis=1)/n;ym=np.sum(np.where(sky,data,0),axis=1)/n
    dx=x-xm[:,None];sxx=np.sum(np.where(sky,dx**2,0),axis=1)
    slope=np.sum(np.where(sky,dx*(data-ym[:,None]),0),axis=1)/sxx
    residual=np.where(sky,data-ym[:,None]-slope[:,None]*dx,np.nan)
    scatter=mad_std(residual,axis=1,ignore_nan=True)**2*n/(n-2)
    if variance is None:variance=np.broadcast_to(scatter[:,None],data.shape)
    else:
        if np.shape(variance)!=data.shape:raise ValueError('方差图与图像尺寸不一致。')
        extra=np.maximum(0,scatter-np.nanmedian(np.where(sky,variance,np.nan),axis=1))
        variance=np.asarray(variance,float)+extra[:,None]
    vsky=np.where(sky,variance,0);covariance=np.zeros((ny,2,2))
    covariance[:,0,0]=vsky.sum(axis=1)/n**2
    covariance[:,0,1]=covariance[:,1,0]=(vsky*dx).sum(axis=1)/(n*sxx)
    covariance[:,1,1]=(vsky*dx**2).sum(axis=1)/sxx**2
    basis=np.stack((np.ones(offset.shape),offset-xm[:,None]),axis=-1)
    background=ym[:,None]+slope[:,None]*basis[:,:,1]
    patch=data[rows,columns]-background;v=variance[rows,columns]
    valid&=np.isfinite(patch)&np.isfinite(v)&(v>0)
    good_rows = valid.sum(axis=1) >= 3
    if good_rows.mean() < MIN_EXTRACTION_VALID_FRACTION:
        raise ValueError(f'{np.count_nonzero(~good_rows)}/{ny} 个色散采样的孔径内有效像素少于 3 个，请检查孔径和掩模。')
    valid[~good_rows] = False
    return patch,v,valid,covariance,basis,half+centers-np.floor(centers),background,columns,ym


def initial_aperture_sum(samples):
    data,v,good,cov,basis,_,_,_,sky=samples
    weights=good.astype(float);q=np.einsum('nk,nki->ni',weights,basis)
    error=np.sqrt(np.sum(np.where(good,v,0),axis=1)+np.einsum('ni,nij,nj->n',q,cov,q))
    usable = good.any(axis=1)
    counts = np.sum(np.where(good,data,0),axis=1)
    return np.where(usable,counts,np.nan),np.where(usable,sky,np.nan),np.where(usable,error,np.nan)


def extract_horne86(image,prepared,selection,profile_step=150):
    """specreduce Horne extraction, with native-pixel registration and the accepted aperture/sky."""
    data,v,good,cov,basis,centers,sky,columns,_=selection.pop('_samples',None) or extraction_samples(
        image,selection['trace'],aperture_limits(selection),selection['sky_regions'],prepared.get('variance'),prepared.get('mask'))
    ny,width=data.shape;diagonal=np.einsum('nki,nij,nkj->nk',basis,cov,basis)
    snr=np.asarray(selection['counts'])/np.asarray(selection['error'])
    bins=max(2,ny//profile_step)
    empirical=np.nanmedian(snr)*np.sqrt(ny/bins)>=15
    kind='interpolated_profile' if empirical else 'gaussian'
    poisson=prepared.get('poisson_scale');scale=np.zeros(data.shape) if poisson is None else poisson[np.arange(ny)[:,None],columns]
    base=np.maximum(v-np.maximum(data+sky,0)*scale,0);working=v.copy();last=selection['counts']
    lower,upper=aperture_limits(selection);offset=np.arange(width)[None,:]-centers[:,None]
    aperture=(offset>=lower)&(offset<=upper)
    usable = good.any(axis=1)
    frame=CCDData(np.where(good,data,0).T,unit=u.adu,mask=((~good&aperture)|~usable[:,None]).T)
    trace=FlatTrace(frame,float(np.median(centers)));trace.trace=centers
    for iteration in range(20):
        frame.uncertainty=VarianceUncertainty(np.where(good,working+diagonal,1e30).T)
        extractor=ApertureHorneExtract(frame,trace,spatial_profile=dict(name=kind,n_bins_interpolated_profile=bins),
                                      bkgrd_prof=None if empirical else models.Const1D(0,fixed={'amplitude':True}))
        result=extractor.spectrum
        if empirical:
            kernel=extractor._interp_spatial_prof(np.arange(ny),np.arange(width))
            normalization=np.trapezoid(kernel,axis=1)
            if not np.isfinite(kernel).all() or np.any(kernel<0) or np.any(normalization<=0):
                empirical=False;kind='gaussian';continue
        else:
            model=extractor.profile_model
            sigma=float(model.stddev_0.value)
            if not np.isfinite(sigma) or not .6<sigma<selection['ap_half_width']*.9:
                raise ValueError('空间轮廓宽度异常，请检查孔径、背景或目标选择。')
            kernel=model.amplitude_0.value*np.exp(-.5*((np.arange(width)[None,:]-centers[:,None])/sigma)**2)
            normalization=np.full(ny,model.amplitude_0.value*sigma*np.sqrt(2*np.pi))
        norm=np.sum(kernel*aperture,axis=1)
        if not np.isfinite(kernel).all() or np.any(norm<=0):raise ValueError('空间轮廓无效，请检查孔径与背景。')
        profile=np.divide(kernel,norm[:,None],out=np.zeros_like(kernel),where=norm[:,None]>0)
        flux=np.where(usable,result.flux.value*norm/normalization,np.nan)
        inverse=np.where(good,1/(working+diagonal),0);den=np.sum(profile**2*inverse,axis=1)
        weights=np.divide(profile*inverse,den[:,None],out=np.zeros_like(profile),where=den[:,None]>0)
        delta=np.abs(flux-last)/np.maximum(selection['error'],1e-12);last=flux
        if poisson is None or (iteration>0 and np.nanmax(delta)<1e-3):break
        working=base+np.maximum(np.where(usable,flux,0)[:,None]*profile+sky,0)*scale
    else:raise ValueError('Horne 方差迭代未收敛，请检查背景和谱迹。')
    q=np.einsum('nk,nki->ni',weights,basis)
    error=np.sqrt(np.sum(weights**2*np.where(good,working,0),axis=1)+np.einsum('ni,nij,nj->n',q,cov,q))
    sigma=np.sqrt(np.maximum(0,np.sum(profile*(np.arange(width)[None,:]-centers[:,None])**2,axis=1)))
    chi2=np.sum(np.where(good,(data-flux[:,None]*profile)**2/(working+diagonal),0),axis=1)/np.maximum(good.sum(axis=1)-1,1)
    return dict(counts=flux,error=np.where(usable,error,np.nan),
                unweighted_counts=np.where(usable,np.sum(np.where(good,data,0),axis=1),np.nan),
                sky_counts=np.where(usable,np.sum(np.where(aperture,sky,0),axis=1),np.nan),
                sigma=sigma,chi2=np.where(usable,chi2,np.nan),iterations=iteration+1,
                profile_model='EMPIRICAL' if empirical else 'GAUSSIAN',scope='EXTRACTION',normalization='SAME_APERTURE')


def finish_horne_extraction(image,prepared,selection):
    optimal=extract_horne86(image,prepared,selection)
    if np.isfinite(optimal['counts']).mean()<MIN_EXTRACTION_VALID_FRACTION:raise ValueError('Horne86 有效抽谱点不足，请检查谱迹和背景。')
    return dict(selection,counts=optimal['counts'],error=optimal['error'],
                unweighted_counts=optimal['unweighted_counts'],sky_counts=optimal['sky_counts'],extraction_method='HORNE86',
                missing_samples=int(np.count_nonzero(~np.isfinite(optimal['counts']))),
                profile_sigma=float(np.median(optimal['sigma'])),profile_chi2=float(np.nanmedian(optimal['chi2'])),
                extraction_iterations=optimal['iterations'],profile_model=optimal['profile_model'],error_method='CCD_HORNE' if prepared.get('variance') is not None else 'SKY_HORNE')


def annotate_extraction(header,selection):
    header['EXTRMETH']='HORNE86';header['EXTPROF']=selection.get('profile_model','GAUSSIAN')
    header['EXTRPKG']='specreduce 1.9.0'
    header['ERRMODEL']=selection.get('error_method','CCD_HORNE')
    header['ERRSCOPE']='Conditional extraction noise; no profile/calibration covariance'
    if selection.get('missing_samples',0):
        header['EXTNBAD']=(selection['missing_samples'],'Missing samples before resampling')
    for key,name in [('EXTSIG','profile_sigma'),('EXTCHI','profile_chi2'),('EXTITER','extraction_iterations')]:
        if name in selection:header[key]=selection[name]
    header['APLOW'],header['APHIGH']=aperture_limits(selection)
    header['APMODE']=selection.get('aperture_mode','MANUAL')
    if 'aperture_core' in selection:
        header['APFWHM']=(selection['aperture_core']['fwhm'],'90th percentile compact-core FWHM, pixels')
        header['APNSAMP']=(selection['aperture_core']['samples'],'Accepted core-width samples')
    header['SKYGAP']=(SKY_APERTURE_MIN_GAP,'Minimum aperture to sky separation, pixels')


def refine_peak_centers(y: np.ndarray, peaks: np.ndarray, radius: int=3) -> np.ndarray:
    centers = []
    for p in peaks:
        lo = max(0, int(p) - radius)
        hi = min(len(y), int(p) + radius + 1)
        xx = np.arange(lo, hi, dtype=float)
        yy = y[lo:hi].astype(float)
        yy = yy - np.nanmin(yy)
        if np.nansum(yy) > 0:
            centers.append(float(np.nansum(xx * yy) / np.nansum(yy)))
        else:
            centers.append(float(p))
    return np.array(centers, dtype=float)


def arc_flank_center(profile, peak, *, require_flat=False, width=None):
    """Measure the midpoint of both flanks, adapting the window to measured FWHM."""
    peak = int(round(peak))
    if width is None:
        lo, hi = max(0, peak-40), min(len(profile), peak+41)
        local = gaussian_filter1d(np.asarray(profile[lo:hi], float), .8)
        candidates, _ = find_peaks(local, prominence=max(1., .05*np.ptp(local)))
        if not len(candidates):
            return None
        selected = int(np.argmin(abs(candidates+lo-peak)))
        maximum = candidates[selected]
        if abs(maximum+lo-peak) > 6:
            return None
        width = float(peak_widths(local, [maximum], .5)[0][0])
        peak = int(maximum+lo)
    radius = max(10, int(np.ceil(width)))
    lo, hi = peak-radius, peak+radius+1
    if lo < 0 or hi > len(profile):
        return None
    samples = np.asarray(profile[lo:hi], dtype=float)
    if not np.isfinite(samples).all():
        return None
    x = np.arange(lo, hi, dtype=float)
    edge = max(3, radius//5)
    left, right = np.median(samples[:edge]), np.median(samples[-edge:])
    line = samples-np.interp(x, [lo+(edge-1)/2, hi-1-(edge-1)/2], [left, right])
    y = gaussian_filter1d(line, .65, mode='nearest')
    core = max(2, int(np.ceil(width*.35)))
    top = radius-core+np.argmax(y[radius-core:radius+core+1])
    height = y[top]
    noise = max(1., float(mad_std(np.r_[line[:edge], line[-edge:]])))
    if height < 5*noise:
        return None
    centers, widths = [], []
    for fraction in (.4, .55, .7, .85):
        level = fraction*height
        below_left = np.flatnonzero(y[:top] < level)
        below_right = np.flatnonzero(y[top+1:] < level)
        if not len(below_left) or not len(below_right):
            return None
        a, b = below_left[-1], top+1+below_right[0]
        xl = np.interp(level, y[a:a+2], x[a:a+2])
        xr = np.interp(level, y[b-1:b+1][::-1], x[b-1:b+1][::-1])
        centers.append((xl+xr)/2)
        widths.append(xr-xl)
    if widths[1] < 2 or np.ptp(centers) > max(.85, .07*widths[1]):
        return None
    if require_flat and (widths[1] < 5 or widths[-1] < .72*widths[1]):
        return None
    return float(np.median(centers)), height/noise


BLUE_ARC_WAVES = (3888.646, 4026.191)


def recover_blue_arc_lines(profile, atlas, solution, degree, extras):
    """Recover the same weak He I constraints whenever they lie in the observed band."""
    enhanced = gaussian_filter1d(profile - median_filter(profile, 41, mode='nearest'), .8)
    peaks, _ = find_peaks(enhanced, distance=4)
    predicted = np.polyval(solution['coef'], peaks)
    known_pixels, known_waves = solution['matched_pix'], solution['matched_wave']
    found = []
    for nominal in BLUE_ARC_WAVES:
        wave = float(atlas[np.argmin(abs(atlas - nominal))])
        if abs(wave - nominal) >= .05 or np.any(abs(known_waves - wave) < .05):
            continue
        candidates = []
        for peak in peaks[abs(predicted - wave) <= 32.]:
            measurement = arc_flank_center(profile, peak)
            if measurement is not None and measurement[1] >= 7:
                candidates.append(measurement)
        candidates.sort(key=lambda measurement: measurement[1], reverse=True)
        if candidates:
            center, snr = candidates[0]
            # A flat top can make two tentative maxima for the same profile.
            rivals = [score for position, score in candidates[1:] if abs(position - center) > 1.]
            if not rivals or snr >= 1.5 * max(rivals):
                found.append((center, wave))
    for additions in ([found] + [[item] for item in found] if len(found) > 1 else [found]):
        if not additions:
            continue
        pixels, waves = np.asarray(additions).T
        for trial_degree in dict.fromkeys((degree, max(degree, 4))):
            try:
                result = fit_identified_arc(np.r_[known_pixels, pixels], np.r_[known_waves, waves],
                                            trial_degree, len(profile), extras, minimum_lines=10)
            except ValueError:
                continue
            if not np.isin(waves, result['matched_wave']).all():
                continue
            # A blue anchor should not cost substantial coverage elsewhere.
            if (result['nmatch'] < solution['nmatch'] + len(additions) - 2
                    or result['fit_max'] < solution['fit_max']):
                continue
            result['method'] = 'AUTO_BLUE'
            result['peaks'] = np.unique(np.r_[extras['peaks'], pixels])
            return result
    return solution

# Air wavelengths from NIST He/Ne strong-line tables; unresolved 6678/7065 use IRAF henear conventions.
# https://physics.nist.gov/PhysRefData/Handbook/Tables/neontable2.htm
# https://pml.nist.gov/PhysRefData/Handbook/Tables/heliumtable2.htm
HE_NE_INTEGER_AIR_LINES = {3888:3888.646,4026:4026.191,4471:4471.479,4713:4713.146,
    5015:5015.678,5400:5400.5618,5764:5764.4188,5944:5944.8342,6029:6029.9969,
    6217:6217.2812,6266:6266.4950,6304:6304.7889,6334:6334.4278,6506:6506.5281,
    6598:6598.9529,6678:6678.2,6717:6717.0430,6929:6929.4673,7032:7032.4131,
    7065:7065.188,7173:7173.9381,7245:7245.1666,7281:7281.35,7438:7438.899,
    8082:8082.4580,8300:8300.3258,8377:8377.6080,8495:8495.3598}


# Additional He/Ne air wavelengths for all grisms, including red Ne I.
HE_NE_EXTRA_AIR_LINES = (
    3187.745, 3613.643, 3819.6072, 3964.727, 4009.268, 4120.815,
    4387.929, 4437.551, 4921.931, 5047.738, 5330.7775, 5748.299,
    5852.4878, 5875.618, 5881.8952, 5975.534, 6074.3377, 6096.1631,
    6143.0626, 6163.5939, 6382.9917, 6402.246, 6532.8822, 7024.0504,
    7488.8712, 7535.7741, 7544.0443, 7943.1814, 8118.5492, 8136.4054,
    8259.3790, 8266.0772, 8365.7466, 8418.4274, 8463.3575, 8571.3524,
    8591.2584, 8634.6470, 8647.0411, 8654.3831, 8679.4925, 8681.9211,
    8704.1116, 8771.6563, 8780.6226, 8783.7533, 8853.8668, 8865.7552,
    8919.5006, 9148.6716, 9201.7591, 9220.0601, 9300.8527, 9326.5068,
    9425.3788, 9459.2095, 9486.6818, 9534.1629, 9547.4049, 9665.4197,
    10562.4075, 10798.0429, 10830.337, 10844.4772,
)


def load_arc_atlas(path=ARC_LINE_FILE):
    values = np.asarray(np.loadtxt(path), dtype=float).ravel() if Path(path).is_file() else np.array([])
    if not np.isfinite(values).all():
        raise ValueError('灯线表包含无效波长。')
    values = np.array([HE_NE_INTEGER_AIR_LINES.get(int(w), w) if float(w).is_integer() else w for w in values])
    for wave in (*HE_NE_INTEGER_AIR_LINES.values(), *HE_NE_EXTRA_AIR_LINES):
        if not np.any(abs(values - wave) < .05):
            values = np.r_[values, wave]
    return np.unique(values)


def global_line_matches(predicted_wave,atlas_wave,tolerance):
    """Maximum-cardinality one-to-one assignment, then minimum wavelength distance."""
    pred=np.asarray(predicted_wave);atlas=np.asarray(atlas_wave)
    distances=np.abs(pred[:,None]-atlas[None,:])
    penalty=(len(pred)+1)*(tolerance+1)
    real=np.where(distances<=tolerance,distances,penalty*100)
    costs=np.column_stack((real,np.full((len(pred),len(pred)),penalty)))
    rows,cols=linear_sum_assignment(costs)
    return [(int(i),int(j),float(atlas[j]-pred[i])) for i,j in zip(rows,cols)
            if j<len(atlas) and distances[i,j]<=tolerance]


def fit_identified_arc(pixels,waves,degree,length,extras=None,*,minimum_lines=6,residual_limit=ARC_LINE_RESIDUAL_LIMIT):
    """Fit the identified lines, clipping outliers unless screening a provisional match."""
    pixels=np.asarray(pixels,dtype=float);waves=np.asarray(waves,dtype=float)
    order=np.argsort(pixels);pixels=pixels[order];waves=waves[order]
    minimum_lines = max(minimum_lines, degree + 2)
    if len(pixels)<minimum_lines:raise ValueError('有效灯线不足，请补认灯线或降低拟合阶数。')
    if not(np.isfinite(pixels).all() and np.isfinite(waves).all()) or np.any(np.diff(pixels)<=0) or np.any(np.diff(waves)<=0):
        raise ValueError('灯线像素和波长必须一一对应且顺序递增；请检查重复或误认的灯线。')
    keep = np.ones(len(pixels), dtype=bool)
    while True:
        coef = np.polyfit(pixels[keep], waves[keep], degree)
        residual = waves - np.polyval(coef, pixels)
        if residual_limit is None:
            if np.sqrt(np.mean(residual**2))>WAVE_MAX_RMS or np.max(abs(residual))>3*WAVE_MAX_RMS:
                raise ValueError('初始灯线匹配残差过大。')
            break
        retained = np.flatnonzero(keep)
        worst = retained[np.argmax(abs(residual[keep]))]
        if abs(residual[worst]) <= residual_limit:
            break
        if len(retained) == minimum_lines:
            raise ValueError('按 1 Å 残差筛选后有效灯线不足，请检查标认或拟合阶数。')
        keep[worst] = False
    # Reconsider an earlier removal once the dominant mismatch is gone.
    for index in np.flatnonzero(~keep)[np.argsort(abs(residual[~keep]))]:
        trial = keep.copy()
        trial[index] = True
        trial_coef = np.polyfit(pixels[trial], waves[trial], degree)
        if np.all(abs(waves[trial] - np.polyval(trial_coef, pixels[trial])) <= residual_limit):
            keep, coef = trial, trial_coef
    grid=np.linspace(0,length-1,100);dispersion=np.polyval(np.polyder(coef),grid)
    average = float(np.ptp(waves[keep]) / np.ptp(pixels[keep]))
    if not np.isfinite(dispersion).all() or np.any(dispersion <= 0) or np.any(dispersion < .25*average) or np.any(dispersion > 4*average):
        raise ValueError('波长解的色散不单调或边缘外推不稳定，请检查灯线标认。')
    fitted = np.polyval(coef, pixels[keep])
    used_waves = waves[keep]
    residual = used_waves - fitted
    rms = float(np.sqrt(np.mean(residual**2)))
    return dict(extras or {},method='MANUAL',coef=coef,degree=int(degree),rms=rms,
                matched_pix=pixels[keep],matched_wave=used_waves,rejected_pix=pixels[~keep],rejected_wave=waves[~keep],
                fit_wave=fitted,residual=residual,nmatch=int(keep.sum()),coverage=float(np.ptp(used_waves)),
                fit_min=float(used_waves[0]),fit_max=float(used_waves[-1]))


def detect_arc_peaks(profile):
    """Find emission lines and measure their widths before choosing centroid windows."""
    profile = np.asarray(profile, float)
    if profile.ndim != 1 or len(profile) < 30 or not np.isfinite(profile).all():
        raise ValueError('灯谱需要一维、有限的有效像素。')
    enhanced = profile-median_filter(profile, size=151, mode='nearest')
    smooth = gaussian_filter1d(enhanced, 1.2, mode='nearest')
    noise = max(1., float(mad_std(np.diff(smooth)))/np.sqrt(2))
    peaks, props = find_peaks(smooth, prominence=max(ARC_MIN_PROMINENCE, ARC_PEAK_PROM_SIGMA*noise), distance=4)
    if len(peaks) < 8:
        raise ValueError('有效灯线不足8条，请检查灯谱曝光和配置。')
    widths, _, left, right = peak_widths(smooth, peaks, .5)
    strongest = np.argsort(props['prominences'])[-min(12, len(peaks)):]
    fwhm = float(np.median(widths[strongest]))
    keep = (widths >= max(1.5, .4*fwhm)) & (widths <= 3*fwhm)
    peaks, widths = peaks[keep], widths[keep]
    prominence = props['prominences'][keep]
    centers = (left[keep]+right[keep])/2
    for i, (peak, width) in enumerate(zip(peaks, widths)):
        measurement = arc_flank_center(profile, peak, width=width)
        if measurement is not None and abs(measurement[0]-centers[i]) < max(1.5, .2*width):
            centers[i] = measurement[0]
    return dict(peaks=centers, prominences=prominence, peak_widths=widths,
                line_fwhm=fwhm, arc_smooth=smooth)


def arc_pattern_seeds(pixels, prominence, atlas, length):
    """Match three-line spacing patterns, including smooth dispersion curvature."""
    chosen = list(np.argsort(prominence)[-min(12, len(pixels)):])
    for lo, hi in zip(np.linspace(0, length, 13)[:-1], np.linspace(0, length, 13)[1:]):
        within = np.flatnonzero((pixels >= lo) & (pixels < hi))
        if len(within):
            chosen.append(within[np.argmax(prominence[within])])
    chosen = np.unique(chosen)
    observed = np.sort(pixels[chosen])
    triplets = np.array(list(combinations(range(len(atlas)), 3)))
    ratio = (atlas[triplets[:, 1]]-atlas[triplets[:, 0]])/(atlas[triplets[:, 2]]-atlas[triplets[:, 0]])
    order = np.argsort(ratio)
    ratio, triplets = ratio[order], triplets[order]
    seeds = []
    for x0, x1, x2 in combinations(observed, 3):
        fraction = (x1-x0)/(x2-x0)
        if x2-x0 < .4*length or not .12 < fraction < .88:
            continue
        candidates = triplets[np.searchsorted(ratio, fraction-.04):np.searchsorted(ratio, fraction+.04)]
        if not len(candidates):
            continue
        w0, w1, w2 = atlas[candidates].T
        slope = (w2-w0)/(x2-x0)
        quadratic = ((w1-w0)/(x1-x0)-slope)/(x1-x2)
        linear = slope-quadratic*(x0+x2)
        constant = w0-linear*x0-quadratic*x0*x0
        edge_derivative = linear+2*quadratic*(length-1)
        upper = constant+linear*(length-1)+quadratic*(length-1)**2
        # Bound extrapolation relative to each seed's own scale, independent of grism number.
        valid = ((linear > 0) & (edge_derivative > 0)
                 & (np.maximum(linear, edge_derivative) < 2*np.minimum(linear, edge_derivative))
                 & (constant >= EXTRACT_WAVE_RANGE[0]) & (upper <= EXTRACT_WAVE_RANGE[1]))
        coefficients = np.column_stack((quadratic[valid], linear[valid], constant[valid]))
        local_seeds = []
        for offset in range(0, len(coefficients), 512):
            batch = coefficients[offset:offset+512]
            prediction = batch[:, 0, None]*pixels**2+batch[:, 1, None]*pixels+batch[:, 2, None]
            nearest = np.clip(np.searchsorted(atlas, prediction), 1, len(atlas)-1)
            distance = np.minimum(abs(atlas[nearest]-prediction), abs(atlas[nearest-1]-prediction))
            tolerance = np.maximum(1.5, 2*(batch[:, 1, None]+2*batch[:, 0, None]*pixels))
            count = (distance < tolerance).sum(axis=1)
            score = np.minimum(distance/tolerance, 1).sum(axis=1)
            for index in np.lexsort((score, -count))[:5]:
                if count[index] >= 8:
                    local_seeds.append((int(count[index]), float(score[index]), batch[index]))
        local_seeds.sort(key=lambda item: (-item[0], item[1]))
        seeds.extend(local_seeds[:5])
    seeds.sort(key=lambda item: (-item[0], item[1]))
    return seeds


def refine_arc_pattern(pixels, atlas, coefficients, degree, length, extras, fits_by_match):
    previous = None
    solution = None
    for iteration in range(8):
        predicted = np.polyval(coefficients, pixels)
        scale = float(np.median(np.polyval(np.polyder(coefficients), pixels)))
        tolerance = max(2., min(WAVE_MATCH_TOLERANCE, 3*scale))
        matches = global_line_matches(predicted, atlas, tolerance)
        signature = tuple((i, j) for i, j, _ in matches)
        if len(matches)<10 or signature==previous:break
        # Identical pairs have the same clipped fit, regardless of the seed polynomial.
        key=(degree,signature)
        if key not in fits_by_match:
            i,j=zip(*signature)
            try:
                fit=fit_identified_arc(pixels[list(i)],atlas[list(j)],degree,length,extras,minimum_lines=10)
            except ValueError:fit=None
            fits_by_match[key]=fit
        if fits_by_match[key] is None:break
        solution=fits_by_match[key]
        coefficients=solution['coef']
        previous=signature
    return solution


def solve_wavelength_from_arc(arc_spec: np.ndarray, atlas_wave: np.ndarray, wave_range=None, degree=None, blue_reference=None):
    automatic_degree = degree is None
    degree = WAVE_FIT_DEGREE if degree is None else degree
    extras = detect_arc_peaks(arc_spec)
    pixels = extras['peaks']
    atlas = np.unique(np.asarray(atlas_wave, float))
    lower, upper = EXTRACT_WAVE_RANGE if wave_range is None else wave_range
    atlas = atlas[(atlas >= lower) & (atlas <= upper)]
    if len(atlas) < 10 or len(pixels) < 10:
        raise ValueError('自动定标至少需要10条候选灯线和参考谱线。')
    completed = []
    fits_by_match={}
    seen = set()
    for _, _, coefficients in arc_pattern_seeds(pixels, extras['prominences'], atlas, len(arc_spec)):
        predicted = np.polyval(coefficients, pixels)
        matches = global_line_matches(predicted, atlas, max(2., 2*np.median(np.diff(predicted)/np.diff(pixels))))
        signature = tuple((i, j) for i, j, _ in matches)
        if signature in seen:
            continue
        seen.add(signature)
        for trial_degree in (degree, degree+1) if automatic_degree and degree < 5 else (degree,):
            result = refine_arc_pattern(pixels, atlas, coefficients, trial_degree, len(arc_spec), extras, fits_by_match)
            if result is None or np.ptp(result['matched_pix']) < .5*len(arc_spec):
                continue
            result['method'] = 'AUTO_PATTERN'
            completed.append(result)
    if not completed:
        raise ValueError('自动灯线匹配未得到覆盖充分且残差合格的波长解，请手动标认或更换灯谱。')
    preferred = [item for item in completed if item['degree'] == degree]
    best = max(preferred or completed, key=lambda item: (item['nmatch'], item['coverage'], -item['rms']))
    alternatives = [item for item in completed if item['degree'] > degree
                    and item['nmatch'] >= best['nmatch']+3 and item['rms'] < best['rms']]
    if alternatives:
        best = max(alternatives, key=lambda item: (item['nmatch'], item['coverage'], -item['rms']))
    profile = arc_spec if blue_reference is None else blue_reference
    best = recover_blue_arc_lines(profile, atlas, best, degree, best)
    best['line_fwhm'] = extras['line_fwhm']
    return best


def annotate_wavelength(header,solution,wave):
    if solution is None:return
    for key,value in {'WAVERMS':solution['rms'],'WAVENLIN':solution['nmatch'],'WAVEDEG':solution['degree'],
            'WAVEMIN':float(solution['matched_wave'].min()),'WAVEMAX':float(solution['matched_wave'].max())}.items():header[key]=value
    header['WAVEEXTR']=bool(np.any((wave<header['WAVEMIN'])|(wave>header['WAVEMAX'])))
    header['WAVEREF']=f'{ACTIVE_GRISM}_AIR';header['WAVEMETH']=solution.get('method','MANUAL')
    header['HISTORY']='Arc: '+solution.get('method','MANUAL')+'; polynomial fit in air Angstroms.'
    for pixel,value in zip(solution['matched_pix'],solution['matched_wave']):
        header['HISTORY']=f'Arc point: pixel={pixel:.6f}, air wavelength={value:.6f} A'


def wavelength_at(solution: dict, pixels: np.ndarray):
    return np.polyval(solution['coef'], pixels)


def wavelength_pixel_edges(wave):
    wave=np.asarray(wave,float)
    if wave.ndim!=1 or len(wave)<2 or not np.isfinite(wave).all() or np.any(np.diff(wave)<=0):
        raise ValueError('波长必须为至少两个严格递增的有限数值。')
    return np.r_[wave[0]-(wave[1]-wave[0])/2,(wave[:-1]+wave[1:])/2,wave[-1]+(wave[-1]-wave[-2])/2]


def iraf_table_interpolate(x,table_x,table_y):
    """IRAF xtools INTRP/CODIM1 interpolation for calibration magnitudes and extinction."""
    tx=np.asarray(table_x,float);ty=np.asarray(table_y,float);points=np.asarray(x,float)
    if tx.ndim!=1 or tx.shape!=ty.shape or not len(tx) or not np.isfinite(tx).all() or not np.isfinite(ty).all() or np.any(np.diff(tx)<=0):
        raise ValueError('定标插值表必须有限且波长严格递增。')
    if len(tx)==1:return np.full(points.shape,ty[0])
    upper=np.clip(np.searchsorted(tx,points),1,len(tx)-1)
    left,right=tx[upper-1],tx[upper]
    alpha=(points-left)/(right-left)
    linear=ty[upper-1]+alpha*(ty[upper]-ty[upper-1])
    if len(tx)==2:return linear
    def quadratic(begin):
        a,b,c=tx[begin],tx[begin+1],tx[begin+2]
        return (ty[begin]*(points-b)*(points-c)/((a-b)*(a-c))
                +ty[begin+1]*(points-a)*(points-c)/((b-a)*(b-c))
                +ty[begin+2]*(points-a)*(points-b)/((c-a)*(c-b)))
    p1=quadratic(np.maximum(upper-2,0));p2=quadratic(np.minimum(upper-1,len(tx)-3))
    first=upper==1;last=upper==len(tx)-1
    for boundary,begin,side in [(first,0,'left'),(last,len(tx)-3,'right')]:
        slopes=np.abs(np.diff(ty[begin:begin+3])/np.diff(tx[begin:begin+3]))
        damp=1-abs(slopes[0]-slopes[1])/slopes.sum() if slopes.sum()>0 else 1.
        if side=='left':p1=np.where(boundary,linear+damp*(p2-linear),p1)
        else:p2=np.where(boundary,linear+damp*(p1-linear),p2)
    e1=np.abs(p1-linear);e2=np.abs(p2-linear)
    denominator=e1*alpha+(1-alpha)*e2
    blend=np.divide(e1*alpha,denominator,out=np.zeros_like(linear),where=denominator!=0)
    return np.where(e1+e2>0,blend*p2+(1-blend)*p1,linear)


def standard_bandpasses(wave,counts,header,ref_wave,ref_flux,ext_wave,ext_k):
    """IRAF STANDARD: integrate counts with fractional edge pixels and differential extinction.

    Equal-width bands follow the tutorial's bandwidth=20, bandsep=20. AB
    magnitudes are interpolated before conversion to F_lambda, as in STANDARD.
    Returned count rates are per Angstrom, rather than per detector pixel.
    """
    wave=np.asarray(wave,float);counts=np.asarray(counts,float)
    edges=wavelength_pixel_edges(wave)
    if counts.shape!=wave.shape:raise ValueError('标准星波长和计数长度不一致。')
    exptime=float(header['EXPTIME']);airmass=float(header['AIRMASS'])
    if not(np.isfinite(exptime) and exptime>0 and np.isfinite(airmass) and airmass>0):
        raise ValueError('标准星 EXPTIME / AIRMASS 无效。')
    ref_wave=np.asarray(ref_wave,float);ref_flux=np.asarray(ref_flux,float)
    if len(ref_wave)<2 or np.any(np.diff(ref_wave)<=0) or not np.all(np.isfinite(ref_flux)&(ref_flux>0)):
        raise ValueError('标准星参考流量表无效。')
    ext_order=np.argsort(ext_wave);ext_wave=np.asarray(ext_wave)[ext_order];ext_k=np.asarray(ext_k)[ext_order]
    k=iraf_table_interpolate(wave,ext_wave,ext_k)
    ref_mag=-2.5*np.log10(ref_flux*ref_wave**2/(FNUR_ZERO*2.99792458e18))
    centers=np.arange(wave[0]+STANDARD_BANDWIDTH/2,wave[-1]-STANDARD_BANDWIDTH/2+1e-7,STANDARD_BANDSEP)
    samples=[];responses=[]
    for center in centers:
        if not (max(EXTRACT_WAVE_RANGE[0],ref_wave[0])<=center<=min(EXTRACT_WAVE_RANGE[1],ref_wave[-1])):continue
        lo,hi=center-STANDARD_BANDWIDTH/2,center+STANDARD_BANDWIDTH/2
        weights=np.maximum(0,np.minimum(edges[1:],hi)-np.maximum(edges[:-1],lo))/np.diff(edges)
        used=weights>0
        if not np.isfinite(counts[used]).all():continue
        kc=float(iraf_table_interpolate(center,ext_wave,ext_k))
        integrated=np.sum(weights[used]*counts[used]*10**(.4*airmass*(k[used]-kc)))
        rate=integrated/exptime/STANDARD_BANDWIDTH*10**(.4*airmass*kc)
        magnitude=iraf_table_interpolate(center,ref_wave,ref_mag)
        reference=FNUR_ZERO*10**(-.4*magnitude)*2.99792458e18/center**2
        if np.isfinite(rate) and rate>0:samples.append(center);responses.append(np.log10(reference/rate))
    return np.asarray(samples),np.asarray(responses)


def fit_sensitivity(standard_wave,standard_counts,standard_header,ref_wave,ref_flux,ext_wave,ext_k):
    band_wave,band_response=standard_bandpasses(standard_wave,standard_counts,standard_header,ref_wave,ref_flux,ext_wave,ext_k)
    eligible=np.ones(len(band_wave),bool)
    # Exclude a band if any part overlaps an absorption region.
    for lo,hi in SENSITIVITY_MASK_RANGES:
        eligible&=~((band_wave+STANDARD_BANDWIDTH/2>lo)&(band_wave-STANDARD_BANDWIDTH/2<hi))
    return fit_response_samples(band_wave,band_response,eligible)


@dataclass
class SensitivityModel:
    wave: np.ndarray
    log_response: np.ndarray
    eligible: np.ndarray
    deleted: np.ndarray
    restored: np.ndarray
    keep: np.ndarray
    spline: object
    requested_pieces: int
    pieces: int
    lower: float
    upper: float
    left_slope: float
    right_slope: float
    rms_mag: float

    def evaluate(self,wave):
        """log10(F_lambda / extinction-corrected count rate per Angstrom); linear at edges."""
        w=np.asarray(wave,dtype=float)
        bounded=np.clip(w,self.lower,self.upper)
        return (self.spline(bounded)+np.minimum(w-self.lower,0)*self.left_slope
                +np.maximum(w-self.upper,0)*self.right_slope)

    def annotate(self,header,wave):
        header['SENSFUNC']='spline3';header['SENSORD']=self.pieces
        header['SENSREQ']=self.requested_pieces
        header['SENSMIN']=(self.lower,'First retained response point, Angstrom')
        header['SENSMAX']=(self.upper,'Last retained response point, Angstrom')
        header['SENSRMS']=(self.rms_mag,'Response fit RMS, magnitude')
        header['SENSEXT']='LOCAL_LINEAR'
        header['SENSXTR']=bool(np.any((wave<self.lower)|(wave>self.upper)))
        header['SENSDEL']=int(self.deleted.sum());header['SENSADD']=int(self.restored.sum())
        header['STDBAND']=STANDARD_BANDWIDTH;header['STDSEP']=STANDARD_BANDSEP
        header['STDMETH']='BAND_INTEGRAL';header['SENSUNIT']='COUNTS/S/A'
        header['HISTORY']='STANDARD: 20 A integrated bands, fractional pixels, differential extinction and interpolated AB magnitudes.'
        header['HISTORY']='Response: cubic LSQ spline in log space; count rates per Angstrom.'
        header['HISTORY']='Outside retained support: local linear log-response continuation.'
        if self.pieces!=self.requested_pieces:
            header['HISTORY']=f'Spline pieces reduced {self.requested_pieces} -> {self.pieces}: insufficient independent points.'


def fit_response_samples(wave,log_response,eligible,pieces=SENSITIVITY_PIECES,deleted=None,restored=None):
    """IRAF spline3 basis/order semantics; retain the existing bins and rejection."""
    wave=np.asarray(wave,dtype=float);z=np.asarray(log_response,dtype=float)
    eligible=np.asarray(eligible,dtype=bool)&np.isfinite(wave)&np.isfinite(z)
    deleted=np.zeros(wave.shape,bool) if deleted is None else np.asarray(deleted,dtype=bool).copy()
    if wave.ndim!=1 or wave.shape!=z.shape or wave.shape!=deleted.shape or np.any(np.diff(wave)<=0):
        raise ValueError('Response samples must be increasing one-dimensional arrays.')
    restored=np.zeros(wave.shape,bool) if restored is None else np.asarray(restored,dtype=bool).copy()
    available=eligible&~deleted
    restored &= available
    if available.sum()<7:raise ValueError('响应有效点不足 7 个，请恢复部分点或检查标准星。')
    requested=int(pieces)
    if not 1<=requested<=100:raise ValueError('样条段数应为 1–100。')
    def solve(mask):
        x=wave[mask];y=z[mask]
        for count in range(min(requested,len(x)-3),0,-1):
            knots=np.linspace(x[0],x[-1],count+1)[1:-1]
            try:return LSQUnivariateSpline(x,y,knots,k=3),count
            except ValueError:continue
        raise ValueError('响应样条无法拟合，请恢复部分点或减少段数。')
    keep=available.copy()
    for _ in range(8):
        spline,count=solve(keep)
        resid=z-spline(wave)
        sigma=mad_std(resid[keep])+1e-6
        new=available&((np.abs(resid)<max(3*sigma,.08))|restored)
        if new.sum()<max(7,count+6) or np.array_equal(new,keep):break
        keep=new
    spline,count=solve(keep)
    x=wave[keep]
    left=float(np.polyfit(x[:5]-x[0],spline(x[:5]),1)[0])
    right=float(np.polyfit(x[-5:]-x[-1],spline(x[-5:]),1)[0])
    rms=float(2.5*np.sqrt(np.mean((z[keep]-spline(x))**2)))
    return SensitivityModel(wave.copy(),z.copy(),eligible.copy(),deleted,restored,keep,spline,
                            requested,count,float(x[0]),float(x[-1]),left,right,rms)


def telluric_template_sample(wave,template,shift_pix):
    tw=np.asarray(template['wave']);pixels=np.arange(len(tw),dtype=float)
    positions=np.interp(wave,tw,pixels,left=np.nan,right=np.nan)+shift_pix
    # IRAF shifts the transmission J before applying the optical-depth exponent.
    shifted_transmission=np.interp(positions,pixels,np.exp(-np.asarray(template['tau'])),left=1.,right=1.)
    tau=-np.log(np.clip(shifted_transmission,1e-12,1.))
    tau=np.where(np.isfinite(positions),tau,0.)
    valid=np.interp(positions,pixels,np.asarray(template['valid'],dtype=float),left=0.,right=0.)>.999
    return tau,valid


def telluric_shift_fields(shift_pix,template):
    return {'shift_pix':float(shift_pix),'shift_A':-float(shift_pix)*float(np.median(np.diff(template['wave'])))}


def fit_telluric(wave, flux, counts, error, template, airmass, fixed=None):
    """局部平滑连续谱 + 位移 + 光学深度缩放；不对科学谱作平滑。"""
    from scipy.optimize import least_squares
    ratio=float(airmass)/float(template['airmass'])
    if not np.isfinite(ratio) or ratio<=0:raise ValueError('目标/标准星的 airmass 必须为正数。')
    if fixed is not None:
        shift=float(fixed['shift_pix']) if 'shift_pix' in fixed else -float(fixed['shift_A'])/float(np.median(np.diff(template['wave'])))
        scale=float(fixed['scale'])
        if not np.isfinite(shift) or not np.isfinite(scale) or scale<0:raise ValueError('shift 必须有效，scale 必须>=0。')
        available=bool(template.get('ranges',TELLURIC_RANGES))
        return dict(usable=scale>0 and available,species='GLOBAL',manual=True,scale=scale,alpha=ratio*scale,boundary=False,
                    reason=('手动参数直接应用' if available else '观测谱没有覆盖可用的吸收带') if scale>0 else 'scale=0，已停用吸收修正',**telluric_shift_fields(shift,template))
    species = 'GLOBAL'
    ranges = template.get('ranges',TELLURIC_RANGES)
    if not ranges:return {'usable':False,'species':species,'reason':template.get('reason','标准星没有可用的吸收带')}
    group_tau = template['tau']
    region_id = np.full(len(wave), -1, dtype=int)
    for (j, (lo, hi)) in enumerate(ranges):
        region_id[(wave >= lo - TELLURIC_FIT_PADDING_A) & (wave <= hi + TELLURIC_FIT_PADDING_A)] = j
    good = (region_id >= 0) & np.isfinite(flux) & (flux > 0) & np.isfinite(error) & (error > 0) & np.isfinite(counts) & (counts > 0)
    if good.sum() < max(30, 6 * len(ranges)):
        return {'usable': False, 'reason': '可用于拟合的科学谱像素不足', 'species': species}
    w = wave[good]
    z = np.log(flux[good])
    rid = region_id[good]
    noise = np.clip(error[good] / np.abs(counts[good]), 0.01, 1.0)
    degree = TELLURIC_SCI_CONTINUUM_DEGREE
    columns = []
    for (j, (lo, hi)) in enumerate(ranges):
        x = (w - 0.5 * (lo + hi)) / (0.5 * (hi - lo) + TELLURIC_FIT_PADDING_A)
        for power in range(degree + 1):
            columns.append(np.where(rid == j, x ** power, 0.0))
    design = np.column_stack(columns)
    ratio = airmass / template['airmass']

    def shifted_tau(shift):
        return telluric_template_sample(w,template,shift)[0]
    base_coef = np.linalg.lstsq(design / noise[:, None], z / noise, rcond=None)[0]
    base_resid = (z - design @ base_coef) / noise
    baseline = float(np.mean(2 * (np.sqrt(1 + base_resid ** 2) - 1)))
    if np.ptp(group_tau) < 0.02:
        return {'usable': False, 'species': species, 'reason': '标准星模板吸收太弱，无法可靠拟合'}

    def residual(parameters):
        (shift, scale) = parameters[:2]
        return (z - design @ parameters[2:] + ratio * scale * shifted_tau(shift)) / noise
    lower = np.r_[TELLURIC_SHIFT_LIMITS_PIX[0], TELLURIC_SCALE_LIMITS[0], np.full(design.shape[1], -np.inf)]
    upper = np.r_[TELLURIC_SHIFT_LIMITS_PIX[1], TELLURIC_SCALE_LIMITS[1], np.full(design.shape[1], np.inf)]
    crosscorr = []
    coarse = []
    centered = z - design @ base_coef
    for shift in np.linspace(*TELLURIC_SHIFT_LIMITS_PIX, 49):
        tau = shifted_tau(shift)
        trend = np.linalg.lstsq(design / noise[:, None], tau / noise, rcond=None)[0]
        tau_centered = tau - design @ trend
        numerator = -np.sum(centered / noise * (tau_centered / noise))
        denominator = np.sqrt(np.sum((centered / noise) ** 2) * np.sum((tau_centered / noise) ** 2))
        crosscorr.append((numerator / max(denominator, 1e-15), float(shift)))
        scale = np.clip(numerator / max(ratio * np.sum((tau_centered / noise) ** 2), 1e-15), lower[1] + 1e-05, upper[1] - 1e-05)
        coef = np.linalg.lstsq(design / noise[:, None], (z + ratio * scale * tau) / noise, rcond=None)[0]
        score = float(np.mean(2 * (np.sqrt(1 + residual(np.r_[shift, scale, coef]) ** 2) - 1)))
        coarse.append((score, float(shift)))
    correlation_shift = max(crosscorr)[1]
    seeds = list(np.linspace(*TELLURIC_SHIFT_LIMITS_PIX, 5)) + [correlation_shift, min(coarse)[1]]
    best = None
    for shift in sorted(set(seeds)):
        shift = np.clip(shift, lower[0] + 1e-05, upper[0] - 1e-05)
        tau = shifted_tau(shift)
        coef = np.linalg.lstsq(design / noise[:, None], (z + ratio * tau) / noise, rcond=None)[0]
        initial = np.r_[shift, np.clip(1.0, lower[1]+1e-5, upper[1]-1e-5), coef]
        fit = least_squares(residual, initial, bounds=(lower, upper), loss='soft_l1', f_scale=1.0, max_nfev=200, x_scale='jac')
        cost = float(np.mean(2 * (np.sqrt(1 + residual(fit.x) ** 2) - 1)))
        if fit.success and (best is None or cost < best[0]):
            best = (cost, fit)
    if best is None:
        return {'usable': False, 'species': species, 'reason': '优化未收敛'}
    (cost, fit) = best
    (shift, scale) = map(float, fit.x[:2])
    improvement = 1 - cost / max(baseline, 1e-12)
    usable = improvement >= TELLURIC_MIN_IMPROVEMENT and scale > TELLURIC_SCALE_LIMITS[0] + 0.01
    boundary = bool(min(abs(shift - lower[0]), abs(shift - upper[0])) < 0.15 or min(abs(scale - lower[1]), abs(scale - upper[1])) < 0.03)
    return {'usable': bool(usable), 'species': species, **telluric_shift_fields(shift,template), 'scale': scale, 'alpha': ratio * scale, 'improvement': improvement, 'boundary': boundary, 'manual': False, 'crosscorr_shift_pix': correlation_shift, 'reason': '互相关初始化与联合拟合完成' if usable else '没有检测到足够的模板匹配改善，未强行相除'}


def classify_files():
    if RAW_DIR is None:raise ValueError('请通过启动窗口输入日期/目标，或用 --local 选择已有 FITS 目录。')
    return discover_local(RAW_DIR,STANDARD_CATALOG_DIR,target=SCIENCE_NAME,standard=STANDARD_NAME,
        min_exptime=SCIENCE_EXPTIME_MIN)


def make_zero(files, bias_section):
    stack = np.stack([overscan_subtract_trim(i.path,SPEC_TRIMSEC,bias_section)[0] for i in files])
    return sigma_clipped_mean(stack,sigma=4.)


def flat_corrector(data,mask=None):
    """Keep invalid/extreme response pixels masked while making division numerically safe."""
    if isinstance(data,CCDData):
        inherited=data.mask;data=data.data
        if inherited is not None:mask=inherited if mask is None else np.asarray(mask,bool)|inherited
    data=np.array(data,dtype=np.float32,copy=True)
    bad=(~np.isfinite(data))|(data<FLAT_MIN_GOOD)|(data>FLAT_MAX_GOOD)
    if mask is not None:
        if np.shape(mask)!=data.shape:raise ValueError('平场掩膜与图像尺寸不一致。')
        bad|=np.asarray(mask,bool)
    if bad.all():raise ValueError('平场没有有效像素，请更换平场。')
    data[bad]=1.
    return CCDData(data,unit=u.one,mask=bad)


def make_flat(files, zero, bias_section):
    images=[]
    for info in files:
        image=overscan_subtract_trim(info.path,SPEC_TRIMSEC,bias_section)[0]-zero
        rate=image/max(info.exptime,1e-6)
        positive=rate[np.isfinite(rate)&(rate>0)]
        scale=np.nanmedian(positive) if positive.size else np.nanmedian(rate)
        images.append((rate/scale).astype(np.float32))
    combined=ccdproc.Combiner([CCDData(image,unit=u.one,mask=~np.isfinite(image)) for image in images],dtype=np.float32).median_combine()
    flat=combined.data
    flat/=np.nanmedian(flat[np.isfinite(flat)&(flat>0)])
    response=robust_smooth_1d(np.nanmedian(flat,axis=1),151,55)
    response/=np.nanmedian(response)
    reflat=flat/response[:,None]
    reflat/=np.nanmedian(reflat[np.isfinite(reflat)&(reflat>0)])
    reflat=reflat.astype(np.float32)
    illumination=robust_smooth_1d(np.nanmedian(reflat,axis=0),101,35)
    illumination/=np.nanmedian(illumination)
    illumination=illumination.astype(np.float32)
    perflat=reflat/illumination[None,:]
    perflat/=np.nanmedian(perflat[np.isfinite(perflat)&(perflat>0)])
    return perflat.astype(np.float32),flat_corrector(perflat,combined.mask)


def prepare_object(info,zero,flat,bias_section,cosmic=True,return_noise=False):
    image,header,_=overscan_subtract_trim(info.path,SPEC_TRIMSEC,bias_section)
    frame=ccdproc.subtract_bias(CCDData(image,unit=u.adu,meta=header,mask=~np.isfinite(image)),CCDData(zero,unit=u.adu),add_keyword=False)
    try:
        gain=float(header.get('GAIN',np.nan))
        readnoise=float(next((header[k] for k in ('RDNOISE','READNOIS','READNOISE') if k in header),np.nan))
    except (ValueError,TypeError):gain=readnoise=np.nan
    valid=np.isfinite(gain) and gain>0 and np.isfinite(readnoise) and readnoise>=0
    if valid:frame=ccdproc.create_deviation(frame,gain=gain*u.electron/u.adu,readnoise=readnoise*u.electron,disregard_nan=True,add_keyword=False)
    flat=flat_corrector(flat)
    frame=ccdproc.flat_correct(frame,flat,norm_value=1.,add_keyword=False)
    header['FLATBPM']='CCDData.mask';header['NFLATBAD']=int(flat.mask.sum())
    variance=frame.uncertainty.represent_as(VarianceUncertainty).array.astype(np.float32) if valid else None
    if valid:frame.uncertainty=VarianceUncertainty(variance)
    if cosmic:
        mask,frame.data=detect_cosmics(frame.data.astype(np.float32),inmask=frame.mask,invar=variance,
            gain=gain if valid else 1.,readnoise=readnoise if valid else 6.5,satlevel=np.inf,
            sigclip=4.5,objlim=5.,niter=4,cleantype='medmask')
        frame.mask|=mask
        header['CRMETHOD']='LACOSMIC';header['CRNPIX']=int(mask.sum());header['CRSIGCL']=4.5
    noise=dict(variance=variance,mask=frame.mask,method='CCD_SKYFIT' if valid else 'EMPIRICAL_SKY',
               poisson_scale=np.where(flat.mask,0.,1/(gain*flat.data)).astype(np.float32) if valid else None)
    header['ERRMODEL']=noise['method'];header['ERRSCOPE']='Extraction random noise; calibration covariance not included';header['EXTRMETH']='HORNE86'
    if valid:header['ERRGAIN']=gain;header['ERRREAD']=readnoise
    image=frame.data.astype(np.float32,copy=False)
    return (image,header,noise) if return_noise else (image,header)


def prepare_trace_data(image,step=TRACE_STEP,noise=None):
    data=np.asarray(image,dtype=float)
    if noise is not None and noise.get('mask') is not None and np.any(noise['mask']):
        data=data.copy();bad=np.asarray(noise['mask'],bool)|~np.isfinite(data);x=np.arange(data.shape[1])
        for row in np.flatnonzero(bad.any(axis=1)):
            good=~bad[row]
            if not good.any():raise ValueError('一整行没有有效像素，无法追迹，请更换平场或数据。')
            data[row,bad[row]]=np.interp(x[bad[row]],x[good],data[row,good])
    smooth=(move_median(np.pad(data,((0,0),(50,50)),mode='edge'),window=101,axis=1)[:,100:]
            if np.isfinite(data).all() else median_filter(data,size=(1,101),mode='nearest'))
    residual=data-smooth
    high,low=np.nanpercentile(residual,[80,30],axis=0)
    profile=high-low
    profile=gaussian_filter1d(profile,3,mode='nearest')
    strips=[(y,np.nansum(residual[max(0,y-step//2):min(image.shape[0],y+step//2)],axis=0))
            for y in range(step//2,image.shape[0],step)]
    return {'source_id':id(image),'step':step,'profile':profile,'strips':strips,'residual':residual,
            'variance':None if noise is None else noise['variance'],
            'error_method':'EMPIRICAL_SKY' if noise is None else noise['method'],
            'poisson_scale':None if noise is None else noise.get('poisson_scale'),
            'mask':None if noise is None else noise.get('mask')}


def nearest_clicked_trace(prepared,x,y):
    residual=prepared['residual'];ny=residual.shape[0]
    row=int(np.clip(round(y),0,ny-1))
    local=np.nansum(residual[max(0,row-20):min(ny,row+21)],axis=0)
    smooth=gaussian_filter1d(local,2,mode='nearest')
    noise=max(mad_std(np.diff(smooth)),1e-6)
    peaks,_=find_peaks(smooth,prominence=2*noise,distance=3)
    nearby=peaks[np.abs(peaks-x)<=CLICK_SEARCH_RADIUS]
    if not nearby.size:
        raise ValueError('No significant trace near the pointer. Click closer to the spectrum.')
    peak=int(nearby[np.argmin(np.abs(nearby-x))])
    neighbours=np.abs(peaks-peak);neighbours=neighbours[neighbours>3]
    window=min(LOCK_HALF_WINDOW,max(4,int(neighbours.min()/2)-1)) if neighbours.size else LOCK_HALF_WINDOW
    return float(peak),int(window)


def extraction_reference(prepared):
    middle=prepared['residual'].shape[0]/2
    row,profile=min(prepared['strips'],key=lambda item:abs(item[0]-middle))
    return float(row),np.asarray(profile,dtype=float)


def aperture_limits(aperture):
    if isinstance(aperture,dict):return aperture.get('ap_lower',-aperture['ap_half_width']),aperture.get('ap_upper',aperture['ap_half_width'])
    if np.ndim(aperture)==0:return -float(aperture),float(aperture)
    return tuple(map(float,aperture))


def background_limits(aperture,inner,outer):
    """Move symmetric sky bands outwards, preserving their width and minimum gap."""
    if not np.isfinite([inner,outer]).all() or not 0<inner<outer:raise ValueError('背景内外界须满足 0 < 内界 < 外界。')
    lower,upper=aperture_limits(aperture)
    adjusted=max(inner,float(np.ceil(max(-lower,upper)+SKY_APERTURE_MIN_GAP)))
    return adjusted,outer+adjusted-inner


def local_background_limits(aperture,core):
    """Sample the nearby extended background beyond the fitted point-source wings."""
    lower,upper=aperture_limits(aperture)
    fwhm=float(core['fwhm'])
    inner=int(np.ceil(max(-lower,upper)+SKY_APERTURE_MIN_GAP))
    inner=max(inner,int(np.ceil(2*fwhm)))
    return inner,inner+int(np.ceil(max(15.,2.5*fwhm)))


def validate_sky_gap(aperture,regions):
    lower,upper=aperture_limits(aperture)
    if not regions:raise ValueError('请至少选择一段背景。')
    for lo,hi in regions:
        if not np.isfinite([lo,hi]).all() or lo>=hi:raise ValueError('背景范围起点需小于终点。')
        if not (hi<=lower-SKY_APERTURE_MIN_GAP+1e-9 or lo>=upper+SKY_APERTURE_MIN_GAP-1e-9):
            raise ValueError(f'背景区与孔径边界至少需要间隔 {SKY_APERTURE_MIN_GAP:g} 个像素，请向外移动背景区。')


def fit_aperture_core(profile,center):
    """Estimate a compact Gaussian core above a locally curved extended background."""
    from scipy.optimize import least_squares
    radius=24
    lo=max(0,int(center)-radius);hi=min(len(profile),int(center)+radius+1)
    x=np.arange(lo,hi,dtype=float)-center
    y=np.asarray(profile[lo:hi],float)
    good=np.isfinite(y)
    if good.sum()<35:raise ValueError('紧致谱峰附近有效像素不足，请手动设置孔径。')
    x,y=x[good],y[good];z=x/radius
    edge=abs(x)>.65*radius
    if edge.sum()<8:raise ValueError('谱峰太靠近图像边缘，请手动设置孔径。')
    noise=max(float(mad_std(np.diff(y,2)))/np.sqrt(6),1e-6)
    background=np.polynomial.polynomial.polyfit(z[edge],y[edge],2)
    amplitude=max(y[abs(x)<3])-background[0]
    scale=max(noise,amplitude/100)
    def model(p):
        return p[0]*np.exp(-.5*((x-p[1])/p[2])**2)+np.polynomial.polynomial.polyval(z,p[3:])
    results=[least_squares(lambda p:(model(p)-y)/scale,[max(amplitude,noise),0,sigma,*background],
        bounds=([0,-2,.8,-np.inf,-np.inf,-np.inf],[np.inf,2,8,np.inf,np.inf,np.inf]),
        loss='soft_l1',x_scale='jac',max_nfev=200) for sigma in (1.5,3.,5.)]
    fit=min(results,key=lambda result:result.cost)
    amp,offset,sigma=fit.x[:3]
    if (not fit.success or amp<8*noise or not .85<sigma<7.6 or abs(offset)>1.9
            or np.median(abs(model(fit.x)-y))>max(3*noise,.1*amp)):
        raise ValueError('紧致谱峰宽度无法可靠确定，请检查目标或手动设置孔径。')
    return dict(fwhm=float(2*np.sqrt(2*np.log(2))*sigma),offset=float(offset))


def aperture_profile(image,prepared,row=None):
    if row is None:row,_=extraction_reference(prepared)
    ny=len(image)
    lo=max(0,min(ny-AUTO_APERTURE_NSUM,int(row)-AUTO_APERTURE_NSUM//2))
    data=np.array(image[lo:lo+AUTO_APERTURE_NSUM],dtype=float,copy=True)
    bad=~np.isfinite(data);mask=prepared.get('mask')
    if mask is not None:bad|=mask[lo:lo+AUTO_APERTURE_NSUM]
    x=np.arange(data.shape[1])
    for i in np.flatnonzero(bad.any(axis=1)):
        good=~bad[i]
        if not good.any():raise ValueError('自动孔径的参考行没有有效像素。')
        data[i,bad[i]]=np.interp(x[bad[i]],x[good],data[i,good])
    return row,data.sum(axis=0)


def automatic_aperture(image,prepared,center,trace,return_details=False):
    reference_y,_=extraction_reference(prepared)
    rows=np.unique(np.r_[np.linspace(.15,.85,7)*len(image),reference_y].astype(int))
    widths=[]
    for row in rows:
        try:
            core=fit_aperture_core(aperture_profile(image,prepared,row)[1],np.polyval(trace['coef'],row))
            widths.append(core['fwhm'])
        except ValueError:continue
    if len(widths)<max(3,len(rows)//2):
        raise ValueError('多个色散位置未测到稳定的紧致谱峰，请手动设置孔径。')
    widths=np.asarray(widths)
    median=float(np.median(widths));scatter=max(float(mad_std(widths)),.1*median)
    widths=widths[abs(widths-median)<=3*scatter]
    if len(widths)<3:raise ValueError('谱峰宽度随色散变化不稳定，请手动设置孔径。')
    # Use the broad end of the measured seeing to avoid preferential blue-end aperture loss.
    fwhm=float(np.percentile(widths,90))
    half=max(2.5,AUTO_APERTURE_FWHM*fwhm)
    result=((-half,half),dict(fwhm=fwhm,samples=len(widths)))
    return result if return_details else result[0]


def preview_extraction(image,prepared,x,ap,sky_inner,sky_outer,window,sky_regions=None,reference_x=None,trace_override=None):
    nx=image.shape[1]
    lower,upper=aperture_limits(ap);half=max(-lower,upper)
    if not np.isfinite(x) or not 0<=x<nx:raise ValueError('Target x is outside the image.')
    if not np.isfinite([lower,upper]).all() or not -nx<lower<0<upper<nx:raise ValueError('孔径下界须为负，上界须为正。')
    if sky_regions is None:sky_inner,sky_outer=background_limits(ap,sky_inner,sky_outer)
    if not 2<=window<nx:raise ValueError('Invalid trace half-window.')
    regions=list(sky_regions) if sky_regions is not None else [(-sky_outer,-sky_inner),(sky_inner,sky_outer)]
    validate_sky_gap(ap,regions)
    trace=(measure_trace(image,x,TRACE_STEP,window,TRACE_DEGREE,TRACE_EDGE_MARGIN,prepared=prepared)
           if trace_override is None else dict(trace_override))
    reference_y,_=extraction_reference(prepared)
    offset=0.
    if reference_x is not None:
        offset=float(reference_x-np.polyval(trace['coef'],reference_y))
        trace['coef']=trace['coef'].copy();trace['coef'][-1]+=offset;trace['x']=trace['x']+offset
    trace['manual_offset']=offset

    if np.any((trace['x']+lower<0)|(trace['x']+upper>nx-1)):raise ValueError('Aperture crosses the image edge.')
    for lo,hi in regions:
        if np.any(trace['x']+lo<0) or np.any(trace['x']+hi>nx-1):raise ValueError('背景区超出图像边界，请缩小范围。')
    samples=extraction_samples(image,trace,ap,regions,prepared.get('variance'),prepared.get('mask'))
    counts,background,error=initial_aperture_sum(samples)
    return {'_samples':samples,'trace':trace,'counts':counts,'sky':background,'error':error,'error_method':prepared.get('error_method','EMPIRICAL_SKY'),
            'ap_half_width':half,'ap_lower':lower,'ap_upper':upper,
            'sky_inner':min(abs(v) for region in regions for v in region),
            'sky_outer':max(abs(v) for region in regions for v in region),'trace_window':window,
            'sky_regions':regions,'sky_mode':'MANUAL' if sky_regions is not None else 'AUTO',
            'reference_y':reference_y,'reference_x':float(np.polyval(trace['coef'],reference_y)),
            'center_mode':'MANUAL' if reference_x is not None else 'AUTO'}


def automatic_extraction(image,prepared,title,aperture,sky_outer):
    """Choose a trace candidate, then use the ordinary validated extraction path."""
    profile=gaussian_filter1d(np.nanmedian(prepared['residual'],axis=0),2,mode='nearest');nx=image.shape[1]
    margin=min(TRACE_EDGE_MARGIN,max(0,nx//2-1))
    noise=max(mad_std(np.diff(profile)),1e-6)
    peaks,properties=find_peaks(profile,prominence=4*noise,distance=5)
    candidates=[(int(peak),float(prom)) for peak,prom in zip(peaks,properties['prominences']) if margin<=peak<nx-margin]
    if not candidates:
        valid=profile.copy()
        if margin:valid[:margin]=valid[-margin:]=np.nan
        if not np.isfinite(valid).any():raise ValueError('没有有效空间剖面，请检查图像。')
        candidates=[(int(np.nanargmax(valid)),0.)]
    candidates.sort(key=lambda item:(-profile[item[0]],-item[1]))
    errors=[]
    for x,_ in candidates[:5]:
        try:
            trace=measure_trace(image,float(x),TRACE_STEP,LOCK_HALF_WINDOW,TRACE_DEGREE,TRACE_EDGE_MARGIN,prepared=prepared)
            row,_=extraction_reference(prepared);center=float(np.polyval(trace['coef'],row))
            bounds,core=automatic_aperture(image,prepared,center,trace,return_details=True)
            inner,outer=local_background_limits(bounds,core)
            selected=preview_extraction(image,prepared,center,bounds,inner,outer,LOCK_HALF_WINDOW,trace_override=trace)
            selected.update(aperture_mode='AUTO_CORE',aperture_core=core)
            if (np.isfinite(selected['counts']).mean()<MIN_EXTRACTION_VALID_FRACTION
                    or np.nanmedian(selected['counts'])<=0):
                raise ValueError('候选谱迹没有稳定的正净计数。')
            return selected
        except (ValueError,RuntimeError) as exc:errors.append(str(exc))
    raise ValueError('自动选谱未得到可用结果，请点选目标或调整参数。'+(' '+errors[-1] if errors else ''))


def atmospheric_counts(wave,counts,header,extinction):
    exptime,airmass=float(header.get('EXPTIME',0)),float(header.get('AIRMASS',np.nan))
    if exptime<=0 or not np.isfinite(airmass) or airmass<=0:
        raise ValueError('EXPTIME and AIRMASS must be valid positive values.')
    order=np.argsort(extinction[:,0]);table=extinction[order]
    k=iraf_table_interpolate(wave,table[:,0],table[:,1])
    return counts/exptime*10**(.4*k*airmass)


def build_telluric_template(wave,observed,header):
    """Normalize the observed standard continuum, as continuum(type=ratio).

    The flux-reference table belongs to sensitivity calibration and must not
    truncate this template. Unsupported observed bands are explicitly skipped.
    """
    order=np.argsort(wave)
    wave=np.asarray(wave,dtype=float)[order];observed=np.asarray(observed,dtype=float)[order]
    valid=np.isfinite(wave)&np.isfinite(observed)&(observed>0)&(wave>=6700)&(wave<=8500)
    anchors=valid&~range_mask(wave,TELLURIC_RANGES+[(7045,7085),(8420,8480)])
    tau=np.zeros(len(wave));supported=[];skipped=list(TELLURIC_RANGES)
    reason='标准星连续谱有效像素不足，保持未进行吸收修正'
    if anchors.sum()>=30:
        keep=anchors.copy()
        for _ in range(6):
            fit=np.polynomial.Chebyshev.fit(wave[keep],np.log(observed[keep]),3,domain=(6700,8500))
            residual=np.full_like(wave,np.nan);residual[valid]=np.log(observed[valid])-fit(wave[valid])
            scatter=max(mad_std(residual[keep]),.005)
            new=anchors&(np.abs(residual)<max(3*scatter,.03))
            if new.sum()<30 or np.array_equal(new,keep):break
            keep=new
        fit=np.polynomial.Chebyshev.fit(wave[keep],np.log(observed[keep]),3,domain=(6700,8500))
        normalized=observed/np.exp(np.clip(fit(wave),-700,700))
        filled=np.interp(wave,wave[valid],normalized[valid],left=1,right=1)
        raw_tau=-np.log(np.clip(gaussian_filter1d(filled,.45,mode='nearest'),1e-4,1))
        taper=np.zeros(len(wave));skipped=[]
        for lo,hi in TELLURIC_RANGES:
            region=(wave>=lo)&(wave<=hi)
            adequate=(region.sum()>=8 and (valid&region).sum()/max(region.sum(),1)>=.9
                      and wave[valid].min()<=lo and wave[valid].max()>=hi)
            if not adequate:skipped.append((lo,hi));continue
            supported.append((lo,hi))
            edge=np.minimum(wave-lo,hi-wave)
            taper[region]=np.maximum(taper[region],np.sin(.5*np.pi*np.clip(edge[region]/10,0,1))**2)
        tau=raw_tau*taper
        reason='采用标准星观测谱的连续谱归一化模板'
        if skipped:reason+='；缺失波段保持未修正：'+','.join(f'{lo:g}-{hi:g} A' for lo,hi in skipped)
    return {'wave':wave,'tau':tau,'valid':valid,'airmass':float(header['AIRMASS']),
            'name':str(object_from_header(header)),'date':str(header.get('DATE-OBS','')),
            'ranges':supported,'skipped_ranges':skipped,'reason':reason,'method':'STD_CONTINUUM'}


def range_mask(wave,ranges):
    mask=np.zeros(np.shape(wave),dtype=bool)
    for lo,hi in ranges:mask|=(wave>=lo)&(wave<=hi)
    return mask


def apply_telluric(wave,flux,template,header,fit):
    transmission=np.ones(len(wave));quality=np.zeros(len(wave),dtype=np.int16)
    ranges=template.get('ranges',TELLURIC_RANGES)
    skipped=template.get('skipped_ranges',[])
    quality[range_mask(wave,skipped)]|=2
    if fit['usable']:
        tau,support=telluric_template_sample(wave,template,fit.get('shift_pix',-fit.get('shift_A',0)/np.median(np.diff(template['wave']))))
        transmission=np.exp(-fit['alpha']*tau)
        quality[(tau>0)&~support]|=1
        if fit.get('boundary'):quality[range_mask(wave,ranges)]|=2
    else:quality[range_mask(wave,ranges)]|=2
    quality[(transmission<TELLURIC_MIN_TRANSMISSION)|~np.isfinite(transmission)]|=1
    corrected=np.divide(flux,transmission,out=np.full_like(flux,np.nan),where=(quality&1)==0)
    quality[~np.isfinite(corrected)]|=4
    h=header.copy()
    h['TELLCORR']=bool(fit['usable']);h['TELQUAL']='OK' if not quality.any() else 'PARTIAL'
    h['TELMODE']='MANUAL' if fit.get('manual') else 'AUTO'
    h['TELMETH']='MANUAL' if fit.get('manual') else 'XCORR+FIT'
    h['TELSHIFT']=float(fit.get('shift_pix',0));h['TELSHUNI']='pixel';h['TELSH_A']=float(fit.get('shift_A',0));h['TELSCALE']=float(fit.get('scale',0));h['TELALPHA']=float(fit.get('alpha',0))
    h['TELRNG']=','.join(f'{lo:g}:{hi:g}' for lo,hi in ranges)
    h['TELSKIP']=','.join(f'{lo:g}:{hi:g}' for lo,hi in skipped)
    h['TELTMETH']=template.get('method','UNKNOWN')
    h['TELLSTD']=template['name'];h['TELSDATE']=template['date'];h['TELMIN']=TELLURIC_MIN_TRANSMISSION
    h['HISTORY']='One common IRAF pixel shift J(x+dx) and scale for the telluric template.'
    return {'flux':corrected,'transmission':transmission,'quality':quality,'header':h,'fit':fit}


def final_spectrum_stem(header, raw_path=None):
    """Canonical final name: 2026pub_260625_LJT_G3 (without a suffix)."""
    from datetime import date
    object_name=object_from_header(header) or SCIENCE_NAME
    if not object_name:raise ValueError('科学目标 FITS 头没有有效 OBJECT。')
    target=clean_name(re.sub(r'(?i)^(?:SN|AT)[ _-]*(?=\d{4}[a-z])', '', object_name.strip())).lower()
    value=str(header.get('OBSNIGHT') or header.get('DATE-OBS','')).strip()
    match=re.match(r'(\d{4})-?(\d{2})-?(\d{2})',value)
    if match is None and raw_path is not None:
        match=re.search(r'(20\d{2})(\d{2})(\d{2})',Path(raw_path).name)
    if match is None:
        raise ValueError('Cannot determine the science observation date for the output filename.')
    observed=date(*map(int,match.groups())).strftime('%y%m%d')
    grisms=set()
    for key in ['GRISM','GRATING','FILTER']:
        grisms.update(re.findall(r'(?i)(?:grism|(?<![a-z])g)[ _-]*(\d+)\b',str(header.get(key,''))))
    if len(grisms)>1:raise ValueError(f'Inconsistent grism metadata: {sorted(grisms)}')
    if not grisms:
        grisms.update(re.findall(r'(?i)(?:grism|g)[ _-]*(\d+)\b',str(GRISM_KEY or '')))
    if len(grisms)!=1:raise ValueError('Cannot determine the grism for the output filename.')
    return f'{target}_{observed}_LJT_G{int(next(iter(grisms)))}'


def science_export_arrays(wave,flux,quality=None):
    """Use exactly the linear grid saved for each individual science FITS."""
    wave=np.asarray(wave,float);flux=np.asarray(flux,float).copy()
    if quality is not None:flux[(np.asarray(quality)&4)!=0]=np.nan
    mask=np.isfinite(wave)&(wave>=EXTRACT_WAVE_RANGE[0])&(wave<=EXTRACT_WAVE_RANGE[1])
    return onedspec_arrays(wave[mask],flux[mask])


def iraf_equal_real(first,second):
    """IRAF fp_equalr: 32 single-precision epsilons after decimal normalization."""
    first,second=float(np.float32(first)),float(np.float32(second))
    if first==second:return True
    if first==0 or second==0:return False
    e1,e2=np.floor(np.log10(abs(first))),np.floor(np.log10(abs(second)))
    return bool(e1==e2 and abs(first/10**e1-second/10**e2)<=32*np.finfo(np.float32).eps)


def iraf_rebin_spectrum(source,flux,reference):
    """IRAF poly5 pixel averages; share the operator used for sigma propagation."""
    return resample_bands(iraf_rebin_operator(source,reference),[flux])[0]


def linear_resampling_operator(source,reference):
    """The same linear interpolation as onedspec_arrays, expressed as weights."""
    source=np.asarray(source,float);reference=np.asarray(reference,float)
    order=np.argsort(source);x=source[order]
    if len(x)<2 or np.any(np.diff(x)<=0):raise ValueError('波长必须单调且至少有两个点。')
    right=np.clip(np.searchsorted(x,reference,side='right'),1,len(x)-1);left=right-1
    f=np.clip((reference-x[left])/(x[right]-x[left]),0,1);rows=np.arange(len(reference))
    return csr_matrix((np.r_[1-f,f],(np.r_[rows,rows],np.r_[order[left],order[right]])),shape=(len(reference),len(x)))


def iraf_rebin_operator(source,reference):
    """Linear operator for the existing IRAF poly5 pixel-integrated rebin."""
    source=np.asarray(source,float);reference=np.asarray(reference,float);n=len(source)
    if min(n,len(reference))<2:raise ValueError('重采样至少需要两个波长点。')
    ds=(source[-1]-source[0])/(n-1);dr=(reference[-1]-reference[0])/(len(reference)-1)
    if n==len(reference) and iraf_equal_real(source[0],reference[0]) and iraf_equal_real(ds,dr):return eye(n,format='csr')
    if n<4:raise ValueError('IRAF poly5 重采样至少需要4点。')
    basis=eye(n,format='csr');ext=vstack([basis[0],basis,basis[-1]],format='csr')
    coeff=vstack([2*ext[0]-ext[2],2*ext[0]-ext[1],ext,2*ext[-1]-ext[-2],2*ext[-1]-ext[-3],2*ext[-1]-ext[-4]],format='csr')
    nint=lambda x:int(np.copysign(np.floor(abs(x)+.5),x))
    start=max(1,nint((source[0]-.5*ds-reference[0])/dr+1+.01))
    stop=min(len(reference),nint((source[-1]+.5*ds-reference[0])/dr+1-.01))
    edges=np.clip((reference[0]+(np.arange(len(reference)+1)-.5)*dr-source[0])/ds,-.5,n-.5)+1
    rows=np.arange(start-1,stop)
    rows=rows[edges[rows+1]>edges[rows]]
    if not len(rows):return csr_matrix((len(reference),n))
    a,b=edges[rows],edges[rows+1]
    ia,ib=np.floor(a+2).astype(int),np.floor(b+1).astype(int)
    exact=(abs(a+1.5-ia)<1e-5)&(abs(b+.5-ib)<1e-5)
    # Whole pixels use the original IRAF shortcut. Split partial pixels at each knot.
    idx=np.repeat(np.flatnonzero(exact),ib[exact]-ia[exact]+1)
    def within_group(group):
        positions=np.arange(len(group))
        return positions-np.maximum.accumulate(np.where(np.diff(group,prepend=-1)!=0,positions,0))
    whole=ia[idx]-1+within_group(idx)
    first=np.floor(a);parts=(np.ceil(b)-first).astype(int)
    part=np.repeat(np.flatnonzero(~exact),parts[~exact])
    knot=first[part]+within_group(part)
    lo=np.maximum(a[part],knot);hi=np.minimum(b[part],knot+1)
    nodes,gw=np.polynomial.legendre.leggauss(3)
    points=np.r_[whole,((lo+hi)[:,None]/2+(hi-lo)[:,None]/2*nodes).ravel()]
    weights=np.r_[1/np.maximum(ib[idx]-ia[idx],1),((hi-lo)[:,None]/2*gw/(b-a)[part,None]).ravel()]
    dest=np.r_[rows[idx],np.repeat(rows[part],3)]
    integer=np.floor(points).astype(int);fraction=points-integer
    offsets=np.arange(-2,4)
    values=np.tile(weights,(6,1))
    for j in range(6):
        for k in range(6):
            if j!=k:values[j]*=(fraction-offsets[k])/(offsets[j]-offsets[k])
    columns=integer+offsets[:,None]+2
    op=csr_matrix((values.ravel(),(np.tile(dest,6),columns.ravel())),shape=(len(reference),coeff.shape[0]))@coeff
    op.eliminate_zeros();return op


def resample_bands(operator,bands):
    """Propagate flux and diagonal sigma with identical (possibly composed) weights."""
    bands=np.asarray(bands,float);out=[]
    support=operator.copy();support.data=(abs(support.data)>1e-12).astype(float);support.eliminate_zeros()
    occupied=np.asarray(abs(operator).sum(axis=1)).ravel()>0
    for index,values in enumerate(bands):
        bad=~np.isfinite(values)
        data=np.asarray((operator.power(2) if index==3 else operator)@np.where(bad,0,values**2 if index==3 else values)).ravel()
        if index==3:data=np.sqrt(np.maximum(data,0))
        data[(np.asarray(support@bad.astype(float)).ravel()>0)|~occupied]=np.nan;out.append(data)
    return np.asarray(out)


def measure_spectral_shift(ref_wave,ref_flux,wave,flux,science=False):
    """Positive lag means features in the input lie to the red of the reference."""
    step=float(np.median(np.diff(ref_wave)));limit=STACK_MAX_SHIFT_PIX
    grid=np.asarray(ref_wave);x=np.arange(len(grid),dtype=float)
    def features(w,f):
        a=np.interp(grid,w,f,left=np.nan,right=np.nan);valid=np.isfinite(a)
        if valid.sum()<100:return None
        fill=np.interp(x,x[valid],a[valid]);high=fill-median_filter(fill,size=41,mode='nearest')
        noise=float(mad_std(np.diff(high[valid]))/np.sqrt(2))
        if not np.isfinite(noise) or noise<=np.finfo(float).eps*max(np.max(abs(fill)),1e-100):return None
        return high,valid,noise
    first=features(ref_wave,ref_flux);second=features(wave,flux)
    failed=dict(usable=False,lag_pix=0.,shift_A=0.,correlation=0.,nfeatures=0,reason='共同有效谱线不足')
    if first is None or second is None:return failed
    a,va,na=first;b,vb,nb=second
    valid=va&vb&(x>limit+25)&(x<len(x)-limit-26)
    if science:
        for lo,hi in TELLURIC_RANGES+[(5565.,5590.),(5880.,5905.),(6285.,6315.),(6350.,6380.)]:
            valid&=~((grid>=lo-limit*step)&(grid<=hi+limit*step))
    if valid.sum()<100:return failed
    def score(lag,region=valid):
        moved=np.interp(x+lag,x,b);ok=region&(np.interp(x+lag,x,vb.astype(float))>=.999)
        aa=a[ok];bb=moved[ok]
        norm=np.linalg.norm(aa)*np.linalg.norm(bb)
        return float(aa@bb/norm) if len(aa)>20 and norm>0 else -1.
    trials=np.arange(-limit,limit+.01,.25);scores=np.array([score(v) for v in trials]);j=int(np.argmax(scores))
    if j in (0,len(trials)-1):return dict(failed,reason='偏移到达搜索边界')
    fit=minimize_scalar(lambda lag:-score(lag),bounds=(trials[j-1],trials[j+1]),method='bounded')
    lag=float(fit.x);corr=score(lag)
    peaks,_=find_peaks(abs(a),height=5*na,distance=max(8,int(30/step)))
    offsets=[]
    for peak in peaks:
        if not valid[peak] or abs(np.interp(peak+lag,x,b))<4*nb:continue
        region=valid&(abs(x-peak)<12)
        local=minimize_scalar(lambda q:-score(q,region),bounds=(max(-limit,lag-1.5),min(limit,lag+1.5)),method='bounded')
        if score(local.x,region)>.6:offsets.append(float(local.x))
    good=len(offsets)>=3 and np.median(abs(np.asarray(offsets)-lag))<.35 and np.max(abs(np.asarray(offsets)-lag))<1.
    usable=bool(corr>=.6 and good and abs(lag)<limit-.3)
    return dict(usable=usable,lag_pix=lag,shift_A=-lag*step,correlation=corr,nfeatures=len(offsets),
                reason='多条谱线一致' if usable else '相关性或多谱线一致性不足')


def alignment_solutions(records):
    """Measure relative shifts once, always relative to the first exposure."""
    if not records:return []
    _,rw,rr,rs=records[0];solutions=[]
    for index,(_,w,result,sel) in enumerate(records):
        if index==0:
            fit=dict(usable=True,shift_A=0.,lag_pix=0.,correlation=1.,nfeatures=0,reason='参考曝光');method='REFERENCE'
        else:
            science=measure_spectral_shift(rw,rr['flux'],w,result['flux'],science=True)
            sky=(measure_spectral_shift(rw,rs['sky_counts'],w,sel['sky_counts'])
                 if not science['usable'] and 'sky_counts' in rs and 'sky_counts' in sel else dict(usable=False))
            fit=science if science['usable'] or not sky['usable'] else sky;method='SCIENCE' if fit is science else 'SKY'
        solutions.append(dict(fit,method=method))
    return solutions


def align_science_records(records,decisions=None,solutions=None):
    """Apply reviewed shifts only to the coadd; retain every original single exposure."""
    if len(records)<2:return records
    solutions=alignment_solutions(records) if solutions is None else solutions
    if decisions is None:decisions=[dict(mode='auto') for _ in records]
    if len(decisions)!=len(records) or len(solutions)!=len(records):raise ValueError('曝光对齐结果数量不匹配。')
    prepared=[]
    for index,((info,w,result,sel),fit,decision) in enumerate(zip(records,solutions,decisions)):
        mode=decision.get('mode');correction=0.;method=fit['method'];use=True
        if index==0:
            if mode!='auto':raise ValueError('第一张曝光作为参考，必须保留且不施加偏移。')
        elif mode=='exclude':method='EXCLUDED';use=False
        elif mode=='manual':
            correction=float(decision['shift_A']);method='MANUAL'
            if not np.isfinite(correction):raise ValueError('手动对齐偏移必须为有限数值。')
        elif mode=='auto' and fit['usable']:
            correction=fit['shift_A'] if abs(fit['lag_pix'])>=.05 else 0.
        else:raise ValueError(f'{info.path.name} 的偏移未可靠确定，请手动对齐或选择不参与叠加。')
        h=result['header'].copy();h['ALNREF']=records[0][0].path.name;h['ALNMETH']=method
        h['ALNSHFT']=(correction,'Wavelength correction for coadd only, Angstrom')
        h['ALNLAG']=(fit['lag_pix'],'Measured input redward lag, reference pixels')
        h['ALNCORR']=fit['correlation'];h['ALNNLIN']=fit['nfeatures'];h['ALNAPPL']=(bool(correction!=0.),'Coadd only; single exposure unchanged')
        h['ALNUSE']=(use,'Include exposure in final coadd')
        h['HISTORY']=f"Coadd alignment: {method}; correction={correction:.6f} A; single exposure WCS unchanged."
        result['header']=h
        print(f"叠加对齐 {info.path.name}: {method}, 应用修正={correction:.3f} A; {fit['reason']}",flush=True)
        prepared.append((info,np.asarray(w)+correction,dict(result,header=h.copy()),sel))
    return prepared


def combine_science_records(records):
    """One final spectrum per target/date/grism; individual exposures remain in memory."""
    if not records:raise ValueError('没有可叠加的科学曝光。')
    if len(records)==1:
        _,wave,result,selection=records[0]
        return wave,result,selection
    if len({str(info.path.resolve()) for info,_,_,_ in records})!=len(records):
        raise ValueError('叠加列表中出现了重复文件，请选择不同的原始曝光。')
    if len({final_spectrum_stem(result['header'],info.path) for info,_,result,_ in records})!=1:
        raise ValueError('只能叠加同一目标、同一观测日期和同一棱栅的曝光。')
    wave,_=science_export_arrays(records[0][1],records[0][2]['flux'],records[0][2]['quality'])
    step=float((wave[-1]-wave[0])/(len(wave)-1))
    stack=[];band_stack=[];quality=np.zeros(len(wave),dtype=np.int16)
    for _,raw_wave,result,_ in records:
        original,flux=science_export_arrays(raw_wave,result['flux'],result['quality'])
        if 'bands' in result:
            keep=np.isfinite(raw_wave)&(raw_wave>=EXTRACT_WAVE_RANGE[0])&(raw_wave<=EXTRACT_WAVE_RANGE[1])
            operator=iraf_rebin_operator(original,wave)@linear_resampling_operator(np.asarray(raw_wave)[keep],original)
            bands=resample_bands(operator,result['bands'][:,keep]);sampled=bands[0];band_stack.append(bands)
        else:
            sampled=iraf_rebin_spectrum(original,flux,wave)
        stack.append(sampled)
        order=np.argsort(raw_wave)
        flagged=np.interp(wave,np.asarray(raw_wave)[order],((np.asarray(result['quality'])[order]&2)!=0).astype(float),left=0,right=0)>0
        quality[flagged&np.isfinite(sampled)]|=2
    valid_count=np.sum(np.isfinite(stack),axis=0)
    combined=np.full(len(wave),np.nan)
    covered=valid_count>0
    if covered.sum()<2:raise ValueError('科学曝光没有足够的有效流量点可供叠加。')
    combined[covered]=np.nanmean(np.asarray(stack)[:,covered],axis=0)
    quality[~np.isfinite(combined)]|=4
    # first=yes preserves the entire first spectrum's grid, including invalid gaps.
    first=records[0][2]['header']
    h=first.copy()
    for key in ['APCENTER','APHALF','APLOW','APHIGH','APMODE','SKYIN','SKYOUT','SKYMODE','SKYREG','TRCRMS','CLICKX','CLICKY','APREFX','APREFY','APXOFF','CENTERMD','EXTSIG','EXTCHI','EXTITER','EXTNBAD']:
        if key in h:del h[key]
    h['HISTORY']='Observation metadata inherited from first science exposure; individual inputs follow.'
    wave_headers=[r['header'] for _,_,r,_ in records if 'WAVERMS' in r['header']]
    if wave_headers:
        h['WAVERMS']=(max(hh['WAVERMS'] for hh in wave_headers),'Worst individual arc RMS, Angstrom')
        h['WAVENLIN']=min(hh['WAVENLIN'] for hh in wave_headers)
        h['WAVEMIN']=max(hh['WAVEMIN'] for hh in wave_headers);h['WAVEMAX']=min(hh['WAVEMAX'] for hh in wave_headers)
        h['WAVEEXTR']=any(hh.get('WAVEEXTR',False) for hh in wave_headers)
        degrees={hh['WAVEDEG'] for hh in wave_headers};methods={hh.get('WAVEMETH','UNKNOWN') for hh in wave_headers}
        h['WAVEDEG']=next(iter(degrees)) if len(degrees)==1 else 'MIXED'
        h['WAVEMETH']=next(iter(methods)) if len(methods)==1 else 'MIXED'
    for info,_,result,_ in records:
        for history in result['header'].get('HISTORY',[]):
            if str(history).startswith(('Arc:','Arc point:','Flat input:')):h['HISTORY']=str(history)
        if 'WAVERMS' in result['header']:
            h['HISTORY']=f"Arc fit {info.path.name}: file={result['header'].get('ARCFILE','')}, degree={result['header']['WAVEDEG']}, RMS={result['header']['WAVERMS']:.6f} A"
    h['TELLCORR']=all(r['header']['TELLCORR'] for _,_,r,_ in records)
    h['TELMODE']='COMBINED';h['NCOMBINE']=len(records);h['COMBMETH']='AVERAGE'
    h['COMBGRID']=(step,'Reference wavelength step, Angstrom')
    h['COMBFST']=True;h['COMBINTR']='POLY5';h['COMBREJ']='NONE'
    h['COMBSCL']='NONE';h['COMBZERO']='NONE';h['COMBWT']='NONE'
    h['COMBREF']=(records[0][0].path.name,'Reference input')
    h['TOTEXP']=sum(i.exptime for i,_,_,_ in records)
    air=[(i.exptime,result['header'].get('AIRMASS')) for i,_,result,_ in records]
    if all(isinstance(value,(float,int)) and np.isfinite(value) and value>0 for _,value in air):
        h['AIRMASS']=(float(np.average([value for _,value in air],weights=[weight for weight,_ in air])),'Exposure-weighted mean airmass')
    for info,_,result,_ in records:
        h['HISTORY']=f"Input {info.path.name}; DATE-OBS={info.date_obs}; EXPTIME={info.exptime:g} s; arc date {result['header'].get('ARCDATE','unknown')}"
        h['HISTORY']=f"Extraction {info.path.name}: method={result['header'].get('EXTRMETH','HORNE86')}; reference x={result['header'].get('APREFX','unknown')}, y={result['header'].get('APREFY','unknown')}, center mode={result['header'].get('CENTERMD','AUTO')}, offset={result['header'].get('APXOFF',0)}"
        h['HISTORY']=f"Sky {info.path.name}: {result['header'].get('SKYMODE','AUTO')} {result['header'].get('SKYREG','')}"
        h['HISTORY']=f"Telluric shift={result['header'].get('TELSHIFT','unknown')} {result['header'].get('TELSHUNI','Angstrom')}; scale={result['header'].get('TELSCALE','unknown')}"
    h['TELQUAL']='PARTIAL' if quality.any() or any(r['header'].get('TELQUAL')=='PARTIAL' for _,_,r,_ in records) else 'OK'
    h['HISTORY']='IRAF scombine: first=yes combine=average reject=none interp=poly5.'
    h['HISTORY']='scale=none zero=none weight=none; poly5 output-pixel averages.'
    h['HISTORY']='Original reference EXPTIME retained; TOTEXP is the sum of input exposures.'
    result={'flux':combined,'header':h,'quality':quality}
    if band_stack:
        if len(band_stack)!=len(records):raise ValueError('部分曝光缺少四层光谱。')
        data=np.asarray(band_stack);good=np.isfinite(data).all(axis=1);n=good.sum(axis=0)
        bands=np.full((4,len(wave)),np.nan);covered=n>0
        bands[:3,covered]=np.sum(np.where(good[:,None,:],data[:,:3,:],0),axis=0)[:,covered]/n[covered]
        bands[3,covered]=np.sqrt(np.sum(np.where(good,data[:,3,:]**2,0),axis=0)[covered])/n[covered]
        result['bands']=bands;result['flux']=bands[0];result['quality'][~covered]|=4
    h['ALIGNMTH']='RELATIVE_XCORR'
    h['ERRPROP']='LINEAR_WEIGHTS'
    h['ERRSCOPE']='Conditional extraction noise; no profile/calibration covariance'
    for j,(_,_,r,_) in enumerate(records,1):
        h[f'ALS{j:04d}']=(r['header'].get('ALNSHFT',0.),'Applied relative wavelength shift, Angstrom')
        h[f'ALQ{j:04d}']=r['header'].get('ALNMETH','NONE')
    return wave,result,{}


def derived_snr(flux,valid):
    """DER_SNR empirical estimate, retaining original indices across missing pixels.

    Stoehr et al. 2008; https://www.stecf.org/software/ASTROsoft/DER_SNR/
    This diagnostic does not include calibration systematics or noise covariance.
    """
    flux=np.asarray(flux,dtype=float);valid=np.asarray(valid,bool)&np.isfinite(flux)
    if len(flux)<30 or valid.sum()<30:return np.nan
    triples=valid[2:-2]&valid[:-4]&valid[4:]
    if triples.sum()<20:return np.nan
    signal=float(np.median(flux[valid]))
    noise=1.482602/np.sqrt(6.)*np.median(np.abs(2*flux[2:-2]-flux[:-4]-flux[4:])[triples])
    return float(signal/noise) if signal>0 and noise>np.finfo(float).eps*np.max(np.abs(flux[valid])) else np.nan


def spectrum_snr_comparison(individuals,combined,window=400.):
    """Compare all exported spectra on the combined spectrum's reference grid."""
    spectra=[(item['wave'],item['flux']) for item in individuals]+[combined]
    lower=max(max(EXTRACT_WAVE_RANGE[0],np.min(w)) for w,_ in spectra)
    upper=min(min(EXTRACT_WAVE_RANGE[1],np.max(w)) for w,_ in spectra)
    grid=np.asarray(combined[0]);step=float(np.median(np.diff(grid)))
    region=(grid>=lower)&(grid<=upper)
    sampled=np.array([iraf_rebin_spectrum(w,f,grid)[region] for w,f in spectra])
    grid=grid[region]
    valid=np.isfinite(sampled).all(axis=0)&~range_mask(grid,TELLURIC_RANGES)
    edges=np.arange(np.floor(lower/window)*window,upper+window,window)
    centers=[];values=[]
    for lo,hi in zip(edges[:-1],edges[1:]):
        region=(grid>=lo)&(grid<hi)
        if region.sum()<30 or (valid&region).sum()<.7*region.sum():continue
        estimates=[derived_snr(f[region],valid[region]) for f in sampled]
        if not np.isfinite(estimates).all():continue
        centers.append(float(np.median(grid[region])));values.append(estimates)
    curves=np.asarray(values).T if values else np.empty((len(spectra),0))
    medians=np.median(curves,axis=1) if values else np.full(len(spectra),np.nan)
    gains=np.median(curves[-1]/curves[:-1],axis=1) if values else np.full(len(individuals),np.nan)
    return dict(wave=np.asarray(centers),snr=curves,median=medians,gain=gains,
                step=step,window=window,lower=lower,upper=upper)


def annotate_snr(header,diagnostic,index):
    if 'SNRMED' in header:del header['SNRMED']
    header['SNRMETH']=('DER_SNR','Empirical flux-based S/N; no covariance')
    header['SNRSTEP']=(diagnostic['step'],'Shared diagnostic sampling, Angstrom')
    header['SNRBIN']=(diagnostic['window'],'Diagnostic window width, Angstrom')
    header['SNRNWIN']=(len(diagnostic['wave']),'Common valid S/N windows')
    if np.isfinite(diagnostic['median'][index]):
        header['SNRMED']=(float(diagnostic['median'][index]),'Median S/N of common valid windows')
    header['HISTORY']=f'S/N diagnostic: common native-scale sampling and {diagnostic["window"]:g} A windows; telluric bands excluded.'
    header['HISTORY']='Empirical S/N is approximate; spectral structure and correlated noise can affect it.'


def onedspec_arrays(wave, flux):
    """Linear wavelength sampling for an IRAF onedspec primary image.

    Keep the native number of samples and endpoints. Interpolate without
    removing NaNs, so invalid/telluric gaps are not bridged.
    """
    wave=np.asarray(wave,dtype=np.float64);flux=np.asarray(flux,dtype=np.float64)
    if wave.ndim!=1 or flux.shape!=wave.shape or len(wave)<2 or not np.isfinite(wave).all():
        raise ValueError('IRAF output requires at least two finite wavelength coordinates.')
    delta=np.diff(wave)
    if np.all(delta<0):wave=wave[::-1];flux=flux[::-1]
    elif not np.all(delta>0):raise ValueError('Wavelengths must be monotonically ordered.')
    linear=np.linspace(wave[0],wave[-1],len(wave))
    return linear,np.interp(linear,wave,flux)


def spectrum_observation_header(header):
    """Keep raw observation metadata; replace image-format, scaling and WCS cards."""
    h=header.copy()
    if 'ORIGNX' not in h and 'NAXIS1' in header:h['ORIGNX']=header['NAXIS1']
    if 'ORIGNY' not in h and 'NAXIS2' in header:h['ORIGNY']=header['NAXIS2']
    if header.get('BUNIT') and 'ORIGUNIT' not in h:h['ORIGUNIT']=header['BUNIT']
    # Preserve a pointing coordinate even when it existed only in the original image WCS.
    for axis,name in [(1,'RA'),(2,'DEC')]:
        if name not in h and str(header.get(f'CTYPE{axis}','')).upper().startswith(name) and f'CRVAL{axis}' in header:
            h[name]=(header[f'CRVAL{axis}'],f'Original pointing {name} from image WCS, deg')
    scalar={'SIMPLE','BITPIX','NAXIS','EXTEND','XTENSION','PCOUNT','GCOUNT','TFIELDS','THEAP','EXTNAME','EXTVER',
            'BSCALE','BZERO','BLANK','DATAMIN','DATAMAX','CHECKSUM','DATASUM','WCSDIM','DISPAXIS','DC-FLAG',
            'LONPOLE','LATPOLE','ZIMAGE','ZBITPIX','ZCMPTYPE','ZQUANTIZ','ZDITHER0','ZBLANK','ZSIMPLE','ZEXTEND',
            'ZPCOUNT','ZGCOUNT','ZHECKSUM','ZDATASUM'}
    geometry=re.compile(r'^(?:NAXIS\d+|WCSAXES[A-Z]?|WCSNAME[A-Z]?|'
        r'(?:CTYPE|CUNIT|CRVAL|CRPIX|CDELT|CROTA|CNAME|CRDER|CSYER)\d+[A-Z]?|'
        r'(?:CD|PC|PV|PS|LTM|ATM|DTM)\d+_\d+[A-Z]?|(?:LTV|ATV|DTV)\d+|'
        r'WAT\d+_\d+|WAXMAP\d+|APNUM\d+|APID\d+|BANDID\d+|'
        r'(?:A|B|AP|BP)_ORDER|(?:A|B|AP|BP)_\d+_\d+|'
        r'(?:CPDIS|CQDIS|DP|DQ|D2IM|DET2IM)\d+.*|'
        r'(?:ZNAXIS|ZTILE|ZNAME|ZVAL|TTYPE|TFORM|TUNIT|TSCAL|TZERO|TDIM|TNULL)\d*)$')
    for key in list(h.keys()):
        if key in scalar or geometry.fullmatch(key):
            while key in h:del h[key]
    return h


def onedspec_hdu(wave, flux, header, bands=None):
    """IRAF-readable 1D spectrum with the original science observation header."""
    h=spectrum_observation_header(header)
    from datetime import datetime,timezone
    if header.get('DATE'):h['HISTORY']='Original image file DATE: '+str(header['DATE'])
    h['DATE']=(datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%S'),'UTC creation time of reduced FITS')
    data=np.asarray(flux if bands is None else bands[:,None,:],dtype=np.float64)
    primary=fits.PrimaryHDU(data=data,header=h)
    h=primary.header
    step=float((wave[-1]-wave[0])/(len(wave)-1))
    h['OBJECT']=header.get('OBJECT','');h['BUNIT']='erg/cm2/s/A'
    h['WCSDIM']=1;h['WCSAXES']=1;h['DISPAXIS']=1;h['CTYPE1']='LINEAR';h['CUNIT1']='Angstrom'
    h['CRPIX1']=1.;h['CRVAL1']=float(wave[0]);h['CD1_1']=step;h['CDELT1']=step
    h['LTM1_1']=1.;h['DC-FLAG']=0;h['APNUM1']='1 1';h['APID1']=str(h.get('OBJECT',''))
    h['WAT0_001']='system=equispec'
    h['WAT1_001']='wtype=linear label=Wavelength units=angstroms'
    h['FLUXCAL']=True;h['BANDID1']='Flux calibrated spectrum'
    if bands is not None:
        h['WCSDIM']=3;h['WCSAXES']=3
        for axis in (2,3):
            h[f'CTYPE{axis}']='LINEAR';h[f'CRPIX{axis}']=1.;h[f'CRVAL{axis}']=1.;h[f'CD{axis}_{axis}']=1.
            h[f'LTM{axis}_{axis}']=1.;h[f'WAT{axis}_001']='wtype=linear'
        for j,label in enumerate(['spectrum: background fit, weights variance, clean no',
                                'spectrum: background fit, weights none, clean no','background: background fit',
                                'sigma - background fit, weights variance, clean no'],1):h[f'BANDID{j}']=label
        h['ERRPROP']='LINEAR_WEIGHTS'
        h['HISTORY']='Four IRAF bands: optimal, unweighted, background, sigma; all flux calibrated.'
        h['HISTORY']='Sigma propagates extraction noise through fixed calibration and resampling; output covariance not stored.'
    if 'NCOMBINE' not in h:h['NCOMBINE']=1
    finite=np.asarray(flux)[np.isfinite(flux)]
    if finite.size:h['DATAMIN']=float(finite.min());h['DATAMAX']=float(finite.max())
    h['HISTORY']='Original science observation cards retained; 2D image WCS and pixel scaling replaced.'
    h['HISTORY']='Final calibrated flux on linear wavelength grid; one onedspec image.'
    h['HISTORY']='Same sampling count and wavelength endpoints; invalid gaps retained.'
    return primary


def iraf_output_alias(directory):
    """ASCII-only IRAF access path; the actual results stay in OUT_DIR."""
    alias=Path('/tmp/ljt_spectra')
    try:
        if alias.is_symlink():
            return alias if alias.resolve()==Path(directory).resolve() else None
        if alias.exists():return None
        alias.symlink_to(Path(directory).resolve(),target_is_directory=True)
        return alias
    except OSError:return None


def write_final(path,wave,flux,header,bands=None,quality=None,report=True):
    mask=np.isfinite(wave)&(wave>=EXTRACT_WAVE_RANGE[0])&(wave<=EXTRACT_WAVE_RANGE[1])
    if bands is None or np.shape(bands)!=(4,len(wave)):raise ValueError('导出需要四层真实光谱：加权、不加权、背景、sigma。')
    source=np.asarray(wave)[mask];linear=np.linspace(min(source),max(source),len(source))
    bands=np.asarray(bands,float).copy()
    if quality is not None:bands[:,(np.asarray(quality)&4)!=0]=np.nan
    saved=resample_bands(linear_resampling_operator(source,linear),bands[:,mask]);calibrated=saved[0]
    path.parent.mkdir(parents=True,exist_ok=True)
    fits.HDUList([onedspec_hdu(linear,calibrated,header,bands=saved)]).writeto(path,overwrite=True,checksum=True)
    np.savetxt(path.with_suffix('.dat'),np.column_stack((linear,calibrated)),fmt=['%.12f','%.12e'])
    if report:
        report_science_product(path)
    return linear,calibrated


def report_science_product(path):
    print('Saved final spectra:',path,path.with_suffix('.dat'),sep='\n',flush=True)
    alias=iraf_output_alias(path.parent)
    if alias is not None:
        print(f'IRAF: splot {alias/path.name}',flush=True)


def save_science_products(stem,records,review_alignment=None,review_output=None):
    solutions=alignment_solutions(records) if len(records)>1 else None
    decisions=review_alignment(records,solutions) if len(records)>1 and review_alignment is not None else None
    aligned=align_science_records(records,decisions,solutions)
    included=[record for record in aligned if record[2]['header'].get('ALNUSE',True)]
    wave,result,_=combine_science_records(included)
    result=dict(result,header=result['header'].copy())
    result['header']['NCOMBINE']=len(included);result['header']['NSPEC']=len(records)
    result['header']['COMBMETH']='AVERAGE' if len(included)>1 else 'NONE'
    result['header']['TOTEXP']=sum(record[0].exptime for record in included)
    for j,(info,_,item,_) in enumerate(aligned,1):
        result['header'][f'ALS{j:04d}']=item['header'].get('ALNSHFT',0.)
        result['header'][f'ALQ{j:04d}']=item['header'].get('ALNMETH','REFERENCE')
        if not item['header'].get('ALNUSE',True):result['header']['HISTORY']='Excluded from coadd; single retained: '+info.path.name
    individuals=[]
    if len(records)>1:
        for index,(info,w,r,_) in enumerate(records,1):
            sw,sf=science_export_arrays(w,r['flux'],r['quality'])
            header=r['header'].copy();header['NCOMBINE']=1;header['COMBMETH']='NONE'
            header['TOTEXP']=(float(info.exptime),'Single input exposure time, s')
            filename=f'{stem}_exp{index:02d}.fits'
            individuals.append(dict(wave=sw,flux=sf,header=header,name=filename,record=(w,r)))
        comparison=spectrum_snr_comparison(individuals,(wave,result['flux']))
        annotate_snr(result['header'],comparison,-1)
    if review_output is not None:
        preview_wave, preview_flux = science_export_arrays(wave,result['flux'],result['quality'])
        preview = [dict(wave=item['wave'], flux=item['flux'], name=item['name']) for item in individuals]
        chosen = review_output(preview_wave, preview_flux, f'{stem}.fits', result['header'], preview)
        if chosen:
            stem = validate_output_stem(chosen)
    path=OUT_DIR/f'{stem}.fits'
    exports = []
    encoded_links = bool(individuals) and not stem.isascii()
    if encoded_links:
        result['header']['FILEESC'] = ('URLUTF8', 'UTF-8 percent-encoded spectrum filenames')
    for index,item in enumerate(individuals,1):
        annotate_snr(item['header'],comparison,index-1)
        filename=f'{stem}_exp{index:02d}.fits'
        item['header']['COMBFILE']=(quote(path.name) if encoded_links else path.name,'Combined output')
        if encoded_links:
            item['header']['FILEESC'] = ('URLUTF8', 'UTF-8 percent-encoded spectrum filenames')
        result['header'][f'SPEC{index:04d}']=(quote(filename) if encoded_links else filename,'Individual spectrum')
        w,r=item['record']
        exports.append((filename, w, r, item['header']))
    exports.append((path.name, wave, result, result['header']))
    OUT_DIR.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(prefix='.spectra-', dir=OUT_DIR) as temporary:
        stage = Path(temporary)
        for filename, grid, item, header in exports:
            saved_wave, saved_flux = write_final(stage/filename, grid, item['flux'], header,
                                                bands=item['bands'], quality=item['quality'], report=False)
        files = list(stage.iterdir())
        backups = stage/'previous'
        backups.mkdir()
        for source in files:
            target = OUT_DIR/source.name
            if os.path.lexists(target):
                shutil.copy2(target, backups/source.name, follow_symlinks=False)
        published = []
        try:
            for source in files:
                target = OUT_DIR/source.name
                os.replace(source, target)
                published.append(target)
        except OSError:
            for target in published:
                backup = backups/target.name
                if os.path.lexists(backup):
                    os.replace(backup, target)
                else:
                    target.unlink()
            raise
    for filename, *_ in exports:
        report_science_product(OUT_DIR/filename)
    return saved_wave,saved_flux,path


def save_calibration_image(directory,name,image,source_header,inputs,mask=None):
    path=Path(directory)/name;path.parent.mkdir(parents=True,exist_ok=True)
    h=fits.Header()
    for key in ['DATE-OBS','GAIN','RDNOISE','RDSPEED','CCDSUM','INSTRUME','TELESCOP']:
        if key in source_header:h[key]=source_header[key]
    h['OBJECT']=name.removesuffix('.fits');h['BUNIT']='ADU' if name=='Zero.fits' else '1'
    h['IMAGETYP']='MASTER_BIAS' if name=='Zero.fits' else 'NORMALIZED_FLAT'
    h['ORIGTRIM']=SPEC_TRIMSEC;h['DATASEC']=f'[1:{image.shape[1]},1:{image.shape[0]}]'
    paths=inputs.bias if name=='Zero.fits' else inputs.flat
    h['NCOMBINE']=len(paths)
    h['CALMODE']='RAW_COMBINE'
    if name=='perFlat.fits':h['FILTER']=','.join(inputs.config.optics)
    h['HISTORY']='Overscan corrected and trimmed calibration image.'

    for raw in paths:h['HISTORY']='Input: '+Path(raw).name
    hdus=[fits.PrimaryHDU(np.asarray(image,dtype=np.float32),header=h)]
    if mask is not None:
        if np.shape(mask)!=image.shape:raise ValueError('保存的平场掩膜尺寸不匹配。')
        hdus[0].header['MASKEXT']='MASK';hdus[0].header['NBADPIX']=int(np.count_nonzero(mask))
        hdus[0].header['BPM']='perFlat.fits[MASK]'
        hdus.append(fits.ImageHDU(np.asarray(mask,dtype=np.uint8),name='MASK'))
        hdus[-1].header['BUNIT']='1';hdus[-1].header['MASKBAD']=(1,'1=bad pixel, 0=good pixel')
    fits.HDUList(hdus).writeto(path,overwrite=True,checksum=True)
    return path


def reference_arc_spectrum(arc,reference):
    """Reference column used by identify; no target-dependent curved aperture."""
    return np.median(arc[:,max(0,reference-20):min(arc.shape[1],reference+21)],axis=1)


def arc_spatial_profile(arc,column,half_width,bad_pixels=None):
    lo,hi=max(0,column-half_width),min(arc.shape[1],column+half_width+1)
    strip=arc[:,lo:hi]
    if bad_pixels is not None:strip=np.where(bad_pixels[:,lo:hi],np.nan,strip)
    return np.nanmedian(strip,axis=1)


def detect_tilt_lines(tc, arc, bad_pixels=None):
    """Use the same measured-width centroids for identify and spatial reidentify."""
    tc._lines_ref = [detect_arc_peaks(arc_spatial_profile(arc,tc.ref_pixel[0],20,bad_pixels))['peaks']]
    positions, columns = [], []
    for column in tc.cd_samples:
        profile = arc_spatial_profile(arc,column,20,bad_pixels)
        if not np.isfinite(profile).all():
            good = np.flatnonzero(np.isfinite(profile))
            if len(good) < .9*len(profile):
                continue
            profile = np.interp(np.arange(len(profile)), good, profile[good])
        try:
            peaks = detect_arc_peaks(profile)['peaks']
        except ValueError:
            continue
        positions.extend(peaks)
        columns.extend(np.full(len(peaks), column))
    tc._samples_det_x = [np.asarray(positions)]
    tc._samples_det_y = [np.asarray(columns)]


def valid_tilt_samples(tc,anchors,bad_pixels=None):
    """Restrict pinned specreduce matching to accepted lines and valid CCD pixels."""
    ref=np.asarray(tc._lines_ref[0]);anchors=np.asarray(anchors)
    # Count each accepted line once, even when its wings produce multiple peaks.
    good=np.zeros(len(ref),bool)
    for anchor in anchors:
        index=int(np.argmin(abs(ref-anchor))) if len(ref) else -1
        if index>=0 and abs(ref[index]-anchor)<2.:good[index]=True
    def valid_pixels(disp,spatial):
        if bad_pixels is None:return np.ones(np.shape(disp),bool)
        row=np.rint(disp).astype(int);column=np.rint(spatial).astype(int)
        return ~np.any(bad_pixels[np.clip(row[:,None]+np.arange(-4,5),0,bad_pixels.shape[0]-1),column[:,None]],axis=1)
    good&=valid_pixels(ref,np.full(len(ref),tc.ref_pixel[0]))
    tc._lines_ref=[ref[good]]
    if len(ref[good])<8:raise ValueError('已标认且有效的二维参考灯线不足8条。')
    dx,dy=tc._samples_det_x[0],tc._samples_det_y[0];keep=valid_pixels(dx,dy)
    tc._samples_det_x=[dx[keep]];tc._samples_det_y=[dy[keep]]
    tc._samples_rec_x=[np.tile(ref[good],len(tc.cd_samples))]
    tc._samples_rec_y=[np.repeat(tc.cd_samples,len(ref[good]))]
    tc._trees=[KDTree(np.column_stack((dx[keep],dy[keep])))]
    return int((~good).sum())


def measure_tilt_samples(tc, arc, matches, anchors, blue_anchors, bad_pixels):
    """Attach accepted line identities and recover weak blue anchors at each spatial sample."""
    reference, spatial, detector = (np.asarray(values, dtype=float).copy() for values in matches)
    blue_reference, blue_spatial, blue_detector = [], [], []
    for column in tc.cd_samples:
        profile = arc_spatial_profile(arc,column,12,bad_pixels)
        if len(blue_anchors):
            predicted = tc.solution.c2d(blue_anchors, np.full(len(blue_anchors), column))
            for anchor, position in zip(blue_anchors, predicted):
                if not np.isfinite(position):
                    continue
                center = arc_flank_center(profile, position)
                if center is not None and abs(center[0] - position) < 2.5:
                    blue_reference.append(anchor)
                    blue_spatial.append(column)
                    blue_detector.append(center[0])
    reference = anchors[np.argmin(abs(reference[:, None] - anchors[None, :]), axis=1)]
    return np.r_[reference, blue_reference], np.r_[spatial, blue_spatial], np.r_[detector, blue_detector]


@dataclass
class WavelengthCoordinateMap:
    """IRAF-style wavelength = Chebyshev2D(column, line), in one-based image pixels."""
    surface: object
    reference_coef: np.ndarray
    input_shape: tuple
    @property
    def parameters(self):return np.r_[self.reference_coef,self.surface.parameters]
    def wavelength(self,dispersion,spatial):
        dispersion,spatial=np.broadcast_arrays(np.asarray(dispersion),np.asarray(spatial))
        return self.surface(spatial+1,dispersion+1)
    def derivative(self,dispersion,spatial):
        ny,nx=self.input_shape
        spatial,dispersion=np.broadcast_arrays(np.asarray(spatial),np.asarray(dispersion))
        x=2*spatial/(nx-1)-1;y=2*dispersion/(ny-1)-1
        coefficients=np.empty((self.surface.x_degree+1,self.surface.y_degree+1))
        for i in range(coefficients.shape[0]):
            for j in range(coefficients.shape[1]):coefficients[i,j]=getattr(self.surface,f'c{i}_{j}').value
        return np.polynomial.chebyshev.chebval2d(x,y,np.polynomial.chebyshev.chebder(coefficients,axis=1))*2/(ny-1)
    def c2d(self,disp,spatial):
        disp,spatial=np.broadcast_arrays(np.asarray(disp,float),np.asarray(spatial,float))
        target=np.polyval(self.reference_coef,disp);det=disp.copy()
        for _ in range(12):
            derivative=self.derivative(det,spatial)
            if not np.isfinite(derivative).all() or np.any(derivative<=0):raise ValueError('二维波长面不是单调色散关系，请降低阶数或检查灯线。')
            step=(self.wavelength(det,spatial)-target)/derivative;det-=step
            if np.max(abs(step))<1e-8:break
        else:raise ValueError('二维波长面反解未收敛，请降低阶数。')
        return det
    def c2d_derivative(self,disp,spatial):
        det=self.c2d(disp,spatial)
        return np.polyval(np.polyder(self.reference_coef),disp)/self.derivative(det,spatial)


def fit_wavelength_surface(reference_pixels,spatial,detector_pixels,wave_solution,shape,xorder,yorder):
    """Fit normalized tensor Chebyshev terms with IRAF xorder/yorder semantics."""
    if not(1<=xorder<=6 and 2<=yorder<=6):raise ValueError('X order需为1–6；Y order需为2–6，以保留色散关系。')
    anchors=np.asarray(wave_solution['matched_pix']);atlas=np.asarray(wave_solution['matched_wave'])
    index=np.argmin(abs(np.asarray(reference_pixels)[:,None]-anchors[None,:]),axis=1);values=atlas[index]
    x=np.asarray(spatial)+1;y=np.asarray(detector_pixels)+1;ny,nx=shape
    nterms=xorder*yorder;keep=np.ones(len(x),bool)
    if len(np.unique(values))<yorder+1 or len(np.unique(x))<xorder+1 or len(x)<3*nterms:
        raise ValueError('独立灯线或空间采样不足以支持所选X/Y阶数，请降低阶数。')
    fitter=fitting.LinearLSQFitter()
    groups = [values == wave for wave in np.unique(values)]
    for _ in range(8):
        model=fitter(models.Chebyshev2D(xorder-1,yorder-1,x_domain=(1,nx),y_domain=(1,ny)),x[keep],y[keep],values[keep])
        residual=model(x,y)-values;scale=max(float(mad_std(residual[keep])),.03)
        new=np.abs(residual)<max(3*scale,3*wave_solution['rms'],.12)
        # A blend can leave a few apparently good matches while most spatial
        # samples are off-center. Decide from the fitting columns, not QA.
        for group in groups:
            if np.count_nonzero(new & group) * 2 < np.count_nonzero(group):
                new[group] = False
        if np.array_equal(new,keep):break
        if new.sum()<3*nterms:raise ValueError('剔除异常点后拟合约束不足，请降低阶数。')
        keep=new
    model=fitter(models.Chebyshev2D(xorder-1,yorder-1,x_domain=(1,nx),y_domain=(1,ny)),x[keep],y[keep],values[keep])
    if len(np.unique(values[keep]))<yorder+1 or len(np.unique(x[keep]))<xorder+1 or fitter.fit_info['rank']<nterms:
        raise ValueError('剔除异常点后独立灯线或空间约束不足，请降低阶数。')
    return model,values,keep,model(x,y)-values


def trace_arc_lines(arc,wave_solution,bad_pixels=None):
    """specreduce reidentify/fitcoords equivalent, checked at independent spatial samples."""
    ny,nx=arc.shape;reference=nx//2
    # specreduce 1.9 expects dispersion on the last axis.
    smooth=median_filter(np.asarray(arc,float),size=(1,9))
    enhanced=smooth-median_filter(smooth,size=(61,1))
    uncertainty=np.maximum(smooth,0)/1.2+10.
    samples=np.unique(np.r_[np.arange(20,nx-20,50),reference]).astype(int)
    frame=CCDData(enhanced.T,unit=u.adu,uncertainty=VarianceUncertainty(uncertainty.T))
    anchors = np.asarray(wave_solution['matched_pix'])
    waves = np.asarray(wave_solution['matched_wave'])
    blue = np.any(abs(waves[:, None] - BLUE_ARC_WAVES) < .05, axis=1)
    base_anchors = anchors[~blue]
    tc=TiltCorrection(frame,cdisp_ref_pixel=reference,cdisp_samples=samples,disp_axis=1)
    detect_tilt_lines(tc, arc, bad_pixels)
    excluded=valid_tilt_samples(tc,base_anchors,bad_pixels)
    # fit() starts with a cubic model; 1.9 cannot refine it to degree <3.
    initial=tc.fit(degree=3,max_distance=8)
    tc.refine_fit(degree=3,match_distance_bound=1.5)
    rx,spatial,det=measure_tilt_samples(tc,arc,tc.match_lines(max_distance=2.),base_anchors,anchors[blue],bad_pixels)
    unstable = []
    for anchor in anchors:
        selected = abs(rx-anchor) < .05
        offset = det[selected]-tc.solution.c2d(rx[selected],spatial[selected])
        dispersion = float(np.polyval(np.polyder(wave_solution['coef']),anchor))
        if len(offset) >= 8 and mad_std(offset)*dispersion > WAVE_MAX_RMS:
            unstable.append(anchor)
    if unstable:
        retained = ~np.isin(anchors,unstable)
        original = wave_solution
        wave_solution = fit_identified_arc(anchors[retained],waves[retained],wave_solution['degree'],ny,wave_solution,minimum_lines=10)
        wave_solution['rejected_pix'] = np.r_[original['rejected_pix'],anchors[~retained],wave_solution['rejected_pix']]
        wave_solution['rejected_wave'] = np.r_[original['rejected_wave'],waves[~retained],wave_solution['rejected_wave']]
        wave_solution['method'] = original['method']
        accepted = np.isin(rx,wave_solution['matched_pix'])
        rx,spatial,det = rx[accepted],spatial[accepted],det[accepted]
        anchors,waves = wave_solution['matched_pix'],wave_solution['matched_wave']
        blue = np.any(abs(waves[:,None]-BLUE_ARC_WAVES)<.05,axis=1)
    # Held-out columns use the same centroid measurement and remain independent of the fit.
    hold=np.arange(45,nx-20,50).astype(int)
    check=TiltCorrection(frame,cdisp_ref_pixel=reference,cdisp_samples=hold,disp_axis=1)
    detect_tilt_lines(check, arc, bad_pixels);valid_tilt_samples(check,base_anchors,bad_pixels);check.solution=initial
    vx,vs,vd=measure_tilt_samples(check,arc,check.match_lines(max_distance=2.),base_anchors,anchors[blue],bad_pixels)
    # Restrict QA to the manually accepted wavelength anchors; reject blends from identify.
    anchors=np.asarray(wave_solution['matched_pix'])
    near=np.min(abs(vx[:,None]-anchors[None,:]),axis=1)<2.
    vx,vs,vd=vx[near],vs[near],vd[near]
    line_index=np.argmin(abs(vx[:,None]-anchors[None,:]),axis=1)
    check_wave=np.asarray(wave_solution['matched_wave'])[line_index]
    return wave_solution,excluded,rx,spatial,det,vx,vs,vd,check_wave,len(hold)


def fit_tilt_map(arc,wave_solution,xorder=3,yorder=3,bad_pixels=None,*,samples=None):
    if samples is None:samples=trace_arc_lines(arc,wave_solution,bad_pixels)
    wave_solution,excluded,rx,spatial,det,vx,vs,vd,check_wave,n_hold=samples
    ny,nx=arc.shape;reference=nx//2
    anchors,waves=wave_solution['matched_pix'],wave_solution['matched_wave']
    blue=np.any(abs(waves[:,None]-BLUE_ARC_WAVES)<.05,axis=1)
    surface,train_wave,keep,residual=fit_wavelength_surface(rx,spatial,det,wave_solution,arc.shape,xorder,yorder)
    # The wavelength curve on the reference column is the restriction of the fitted 2D surface.
    cx=2*reference/(nx-1)-1
    coefficients=np.array([sum(getattr(surface,f'c{i}_{j}').value*np.polynomial.chebyshev.chebval(cx,np.eye(xorder)[i]) for i in range(xorder)) for j in range(yorder)])
    poly=np.polynomial.Chebyshev(coefficients,domain=(1,ny)).convert(kind=np.polynomial.Polynomial)
    reference_coef=poly(np.polynomial.Polynomial([1.,1.])).coef[::-1]
    tilt=WavelengthCoordinateMap(surface,reference_coef,arc.shape)
    if len(rx)<50 or len(np.unique(spatial))<8:raise ValueError('二维灯线追踪覆盖不足，请更换灯谱。')
    vr_A=tilt.wavelength(vd,vs)-check_wave
    # Select validation lines using training support only, never their validation residual.
    supported=np.isin(check_wave,np.unique(train_wave[keep]))
    rejected_x=np.r_[spatial[~keep],vs[~supported]]+1
    rejected_y=np.r_[det[~keep],vd[~supported]]+1
    rejected_wave=np.r_[train_wave[~keep],check_wave[~supported]]
    rejected_residual=np.r_[residual[~keep],vr_A[~supported]]
    vx,vs,vd,check_wave,vr_A=(a[supported] for a in (vx,vs,vd,check_wave,vr_A))
    validation_bad=np.abs(vr_A)>WAVE_VALIDATION_OUTLIER_LIMIT
    if np.any(validation_bad):
        rejected_x=np.r_[rejected_x,vs[validation_bad]+1]
        rejected_y=np.r_[rejected_y,vd[validation_bad]+1]
        rejected_wave=np.r_[rejected_wave,check_wave[validation_bad]]
        rejected_residual=np.r_[rejected_residual,vr_A[validation_bad]]
        vx,vs,vd,check_wave,vr_A=(a[~validation_bad] for a in (vx,vs,vd,check_wave,vr_A))
    for wave in waves[blue]:
        trained = spatial[keep & (train_wave == wave)]
        validated = vs[check_wave == wave]
        if any(len(columns) < 8 or np.ptp(columns) < .35 * nx for columns in (trained, validated)):
            raise ValueError(f'蓝端灯线 {wave:.3f} Å 的二维追踪覆盖不足，请检查该灯线或换灯谱。')
    if len(vr_A)<40 or len(np.unique(vs))<max(6,int(.75*n_hold)) or np.ptp(vs)<.8*nx:
        raise ValueError('二维波长解独立检验覆盖不足。')
    if vx.min()>anchors.min()+80 or vx.max()<anchors.max()-80:
        raise ValueError('二维波长解缺少蓝端或红端灯线约束。')
    rms=float(np.sqrt(np.mean(vr_A**2)));train_rms=float(np.sqrt(np.mean(residual[keep]**2)))
    reference_rms=float(np.sqrt(np.mean((np.polyval(reference_coef,anchors)-np.asarray(wave_solution['matched_wave']))**2)))
    total=float(max(rms,train_rms,reference_rms))
    if not np.isfinite([rms,train_rms,reference_rms]).all() or total>WAVE_MAX_RMS:
        raise ValueError(f'二维波长独立检验未通过：综合 RMS={total:.3f} Å，最大偏差={np.max(abs(vr_A)):.3f} Å。')
    # Output centers retain integer reference-pixel sampling. Trim only uncovered edges.
    columns=np.arange(nx,dtype=float)
    lo=np.full(nx,-.5);hi=np.full(nx,ny-.5)
    for _ in range(8):
        lo-=(tilt.c2d(lo,columns)+.5)/tilt.c2d_derivative(lo,columns)
        hi-=(tilt.c2d(hi,columns)-(ny-.5))/tilt.c2d_derivative(hi,columns)
    start=max(0,int(np.ceil(np.max(lo)+.5+1e-7)));stop=min(ny-1,int(np.floor(np.min(hi)-.5-1e-7)))
    # Do not discard the first/last row for the exact identity transform.
    if np.max(abs(tilt.c2d(np.zeros(nx),columns)))<1e-7:start=0
    if np.max(abs(tilt.c2d(np.full(nx,ny-1.),columns)-(ny-1)))<1e-7:stop=ny-1
    centers=np.arange(start,stop+1,dtype=float)
    if len(centers)<.9*ny:raise ValueError('二维变换的共同覆盖范围过小，请检查灯线匹配。')
    edges=tilt.c2d((np.r_[centers-.5,centers[-1]+.5])[:,None],columns[None,:])+.5
    if not np.isfinite(edges).all() or np.any(np.diff(edges,axis=0)<=0):raise ValueError('二维坐标映射不是单调映射。')
    if edges.min()<-1e-5 or edges.max()>ny+1e-5:raise ValueError('二维坐标映射超出探测器。')
    final_solution=dict(wave_solution,coef=reference_coef,degree=yorder-1)
    final_solution['fit_wave']=np.polyval(reference_coef,anchors)
    final_solution['residual']=np.asarray(wave_solution['matched_wave'])-final_solution['fit_wave']
    final_solution['rms']=float(np.sqrt(np.mean(final_solution['residual']**2)))
    corners=[float(surface(x,y)) for x,y in [(1,1),(nx,1),(1,ny),(nx,ny)]]
    return dict(tilt=tilt,degree=max(xorder,yorder)-1,xorder=xorder,yorder=yorder,function='chebyshev',
                reference=reference,excluded_lines=excluded,centers=centers,edges=np.clip(edges,0,ny),
                solution=final_solution,identify_solution=wave_solution,rms=rms,total_rms=total,train_rms=train_rms,
                feature_count=int(keep.sum()),corners=corners,validation_rejected=int(validation_bad.sum()),
                rejected_x=rejected_x,rejected_y=rejected_y,rejected_wave=rejected_wave,rejected_residual=rejected_residual,
                sample_x=spatial[keep]+1,sample_y=det[keep]+1,sample_wave=train_wave[keep],sample_residual=residual[keep],
                check_x=vs+1,check_y=vd+1,check_wave=check_wave,check_residual=vr_A,input_shape=arc.shape)


def rectify_image(image,calibration,noise=None):
    """Integrate detector pixels into mapped output bins, with squared variance weights.

    No additional Jacobian is needed: overlap lengths already conserve counts.
    Masks remain excluded from extraction. Preserve finite cleaned values for display;
    do not replace flagged cosmic-ray footprints with artificial dark holes.
    """
    image=np.asarray(image,float)
    if image.shape!=tuple(calibration['input_shape']):raise ValueError('图像与二维定标探测器尺寸不一致。')
    edges=calibration['edges'];left,right=edges[:-1],edges[1:];ny,nx=image.shape
    first=np.floor(left+1e-10).astype(int);last=np.ceil(right-1e-10).astype(int)
    columns=np.broadcast_to(np.arange(nx),left.shape)
    bad=~np.isfinite(image)
    if noise is not None and noise.get('mask') is not None:bad|=noise['mask']
    variance=None if noise is None else noise.get('variance')
    out=np.zeros(left.shape);vout=None if variance is None else np.zeros(left.shape);mask=np.zeros(left.shape,bool)
    for offset in range(int(np.max(last-first))):
        index=first+offset;weight=np.maximum(0,np.minimum(right,index+1)-np.maximum(left,index))
        active=weight>1e-8;index=np.clip(index,0,ny-1)
        invalid=bad[index,columns]
        values=image[index,columns]
        out+=weight*np.where(np.isfinite(values),values,0);mask|=active&invalid
        if variance is not None:
            value=np.asarray(variance)[index,columns];invalid|=~np.isfinite(value)|(value<0)
            vout+=weight**2*np.where(invalid,0,value);mask|=active&invalid
    out = out.astype(np.float32)
    if noise is None:return out
    result=dict(noise,mask=mask,variance=None if vout is None else vout.astype(np.float32),
                poisson_scale=None,method='CCD_RECTIFIED' if vout is not None else 'EMPIRICAL_SKY')
    return out,result


def annotate_rectification(header,calibration,path):
    h=header;h['RECTIFY']=True;h['RECTPKG']='specreduce 1.9.0';h['RECTDEG']=calibration['degree']
    h['RECTFUN']='chebyshev';h['RECTXORD']=calibration['xorder'];h['RECTYORD']=calibration['yorder']
    h['RECTNFIT']=calibration['feature_count'];h['RECTFIT']=calibration['train_rms']
    for key,value in zip(['WAVEC11','WAVECN1','WAVEC1N','WAVECNN'],calibration['corners']):h[key]=(value,'Fitted detector corner wavelength, Angstrom')
    h['RECTREF']=calibration['reference'];h['RECTEXCL']=calibration['excluded_lines'];h['RECTRMS']=(calibration['rms'],'Held-out spatial fit RMS, Angstrom')
    h['RECTNREJ']=(calibration.get('validation_rejected',0),'Rejected held-out centroid outliers')
    h['WAV2DRMS']=(calibration['total_rms'],'Max reference/training/validation RMS (A)')
    h['RECTBEG']=int(calibration['centers'][0]);h['RECTEND']=int(calibration['centers'][-1])
    h['RECTARC']=Path(path).name;h['RECTMETH']='PIXEL_OVERLAP';h['RECTMASK']='ANY_BAD'
    h['HISTORY']='Reference-column identify -> specreduce line tracking + Chebyshev wavelength surface -> count-conserving pixel-overlap rectification before sky subtraction.'
    h['HISTORY']='Rectification propagates diagonal variance and masks. Spectral covariance and mapping-fit uncertainty are not stored.'


def run_reduction(select_spectrum,adjust_telluric,view_final,inputs=None,review_sensitivity=None,review_wavelength=None,progress=None,review_calibrations=None,cache=None,review_rectification=None,review_alignment=None,review_output=None,select_science=None):
    report=progress or (lambda message:None)
    report('读取 FITS 与定标配置')
    inputs=inputs or classify_files()
    cache=cache or ReductionCache()
    configure_grism(inputs.config.grism)
    _,shape=image_header(inputs.science[0])
    _,_,(_,xmax,_,ymax)=parse_iraf_section(SPEC_TRIMSEC)
    if shape[0]<ymax or shape[1]<xmax:
        raise ValueError(f'{ACTIVE_GRISM} 原始图像尺寸 {shape} 不适用于当前裁切 {SPEC_TRIMSEC}，请检查 binning/读出模式。')
    science_infos = [get_info(path) for path in inputs.science]
    bias_header,_=image_header(inputs.bias[0])
    bias_section=BIASSEC_OVERRIDE or bias_header.get('BIASSEC')
    if not bias_section:raise ValueError('所选 bias 缺少 BIASSEC，请设置 BIASSEC_OVERRIDE。')
    print(f'FITS 目标：{inputs.target_name}；标准星：{inputs.standard_name} → {inputs.standard_table.name}；配置：{inputs.config.label()}',flush=True)
    arc_cache={}
    def load_arc(path):
        path=Path(path)
        if path not in arc_cache:
            trimmed,_,_=overscan_subtract_trim(path,SPEC_TRIMSEC,bias_section)
            arc_cache[path]=trimmed-zero
        return arc_cache[path]
    zero=perflat=division=None
    while True:
        if zero is None:
            report('合成 Zero 并保存缓存')
            bias_infos = [get_info(path) for path in inputs.bias]
            bias_header,_=image_header(inputs.bias[0])
            zero_key=('zero',cache.files(inputs.bias),SPEC_TRIMSEC,bias_section)
            zero=cache.calibration(zero_key,lambda:make_zero(bias_infos,bias_section))
            save_calibration_image(inputs.cache_dir or RAW_CACHE_DIR,'Zero.fits',zero,bias_header,inputs)
        if perflat is None:
            report('合成、归一化 perFlat 并保存缓存')
            flat_infos = [get_info(path) for path in inputs.flat]
            flat_key=('flat_mask_v1',cache.files(inputs.flat),zero_key)
            perflat,division=cache.calibration(flat_key,lambda:make_flat(flat_infos,zero,bias_section))
            save_calibration_image(inputs.cache_dir or RAW_CACHE_DIR,'perFlat.fits',perflat,image_header(inputs.flat[0])[0],inputs,mask=division.mask)
        replacement=review_calibrations(zero,perflat,inputs) if review_calibrations is not None else None
        if replacement is None:break
        kind=replacement['kind']
        install_calibration(inputs,kind,replacement)
        perflat=division=None
        if kind=='bias':zero=None;arc_cache.clear()
    atlas=load_arc_atlas(ARC_LINE_FILE)
    def calibrate(path,title):
        report('灯谱识别与波长定标：'+title)
        while True:
            spectrum=None;solution=None;error=None
            try:
                arc=load_arc(path)
                center = arc.shape[1] // 2
                spectrum=reference_arc_spectrum(arc,center)
                blue_reference = np.median(arc[:, max(0, center-40):center+41], axis=1)
                key=('identify',cache.files([path]),zero_key,atlas.tobytes())
                if key not in cache.arc_fits:
                    cache.arc_fits[key]=solve_wavelength_from_arc(spectrum,atlas,blue_reference=blue_reference)
                solution=deepcopy(cache.arc_fits[key])
            except (ValueError,RuntimeError,OSError) as exc:error=str(exc)
            replacement=review_wavelength(spectrum,solution,error,f'{title} | {Path(path).name}',Path(path)) if review_wavelength is not None else None
            if replacement is not None and 'paths' in replacement:
                record_calibration_change(inputs,'arc',replacement,path)
                path=Path(replacement['paths'][0]);continue
            if replacement is not None:solution=replacement.get('solution',solution)
            if solution is None:raise ValueError(error or '灯谱定标未完成。')
            print(f"HeNe: {solution['nmatch']} lines, RMS={solution['rms']:.3f} A",flush=True)
            return Path(path),solution
    accepted_maps={}
    def calibration_map(path,title,*,standard_lamp=False):
        path=Path(path)
        if path in accepted_maps:return path,accepted_maps[path]
        inputs.standard_lamp_day=observing_day(local_frame(inputs.standard)) if standard_lamp else None
        inputs.calibration_defaults.pop('arc',None)
        inputs.rejected_dates['arc']=set()
        xorder,yorder=3,3
        while True:
            chosen,solution=calibrate(path,title)
            automatic_orders = iter(((3,4), (3,5), (4,6))) if (xorder,yorder)==(3,3) else iter(())
            while True:
                report('追踪灯线、拟合二维坐标并检验：'+title)
                key=('trace',cache.files([chosen]),flat_key,tuple(solution['coef']),
                     tuple(solution['matched_pix']),tuple(solution['matched_wave']))
                bundle=None;error=None
                try:
                    if key not in cache.arc_fits:
                        cache.arc_fits[key]=trace_arc_lines(load_arc(chosen),solution,division.mask)
                    def fit_surface():
                        try:return fit_tilt_map(load_arc(chosen),solution,xorder,yorder,samples=cache.arc_fits[key]),None
                        except (ValueError,RuntimeError,TypeError) as exc:return None,str(exc)
                    bundle,error=cache.calibration((key,xorder,yorder),fit_surface)
                except (ValueError,RuntimeError,TypeError) as exc:error=str(exc)
                if bundle is None:
                    alternative = next(automatic_orders,None)
                    if alternative is not None:
                        xorder,yorder = alternative
                        continue
                decision=review_rectification(load_arc(chosen),bundle,error,title,chosen) if review_rectification is not None else None
                if decision is not None and 'paths' in decision:
                    record_calibration_change(inputs,'arc',decision,chosen)
                    path=Path(decision['paths'][0])
                    xorder,yorder=3,3
                    break
                if decision is not None and 'xorder' in decision:
                    automatic_orders=iter(())
                    xorder,yorder=int(decision['xorder']),int(decision['yorder']);continue
                if bundle is None:raise ValueError(error or '二维波长定标失败，请更换灯谱。')
                print(rectification_summary(bundle),flush=True)
                accepted_maps[chosen]=bundle;return chosen,bundle
    first_info=science_infos[0]
    first_arc,first_map=calibration_map(inputs.science_arcs[str(first_info.path)],'Science: '+first_info.object)
    inputs.science_arcs[str(first_info.path)]=first_arc
    def prepare_rectified(info,bundle,arc_path,cosmic):
        image,h,noise=cache.frame(('rectified_v2',cache.files([info.path]),flat_key,cosmic,
            cache.files([arc_path]),tuple(bundle['solution']['coef']),tuple(bundle['tilt'].parameters)),
            lambda:rectified_frame(info,bundle,arc_path,cosmic))
        return image,h,noise
    def rectified_frame(info,bundle,arc_path,cosmic):
        report('预处理并进行二维波长校正：'+info.object)
        image,h,noise=prepare_object(info,zero,division,bias_section,cosmic,return_noise=True)
        image,noise=rectify_image(image,bundle,noise);annotate_rectification(h,bundle,arc_path)
        return image,h,noise
    while True:
        standard_info=get_info(inputs.standard)
        star=local_frame(inputs.standard);standard_description=standard_label(star)
        if observing_day(star)==observing_day(local_frame(first_info.path)):
            standard_arc,standard_map=first_arc,first_map
        else:
            lamp=local_frame(inputs.standard_arc)
            if observing_day(lamp)!=observing_day(star):raise ValueError('跨日期标准星必须配套使用当天灯谱。')
            standard_arc,standard_map=calibration_map(inputs.standard_arc,'Standard: '+standard_description,standard_lamp=True)
            if observing_day(local_frame(standard_arc))!=observing_day(star):
                raise ValueError('更换的灯谱与跨夜标准星观测日期不同，请返回并选择同晚灯谱。')
        inputs.standard_arc=standard_arc
        if inputs.default_standard is None:
            inputs.default_standard=dict(path=inputs.standard,name=inputs.standard_name,
                table=inputs.standard_table,arc=standard_arc,date=observing_day(star))
        report('预处理标准星：'+standard_description)
        standard,standard_header,standard_noise=prepare_rectified(standard_info,standard_map,standard_arc,DO_CRME_STANDARD)
        standard_header['OBJECT']=inputs.standard_name
        selected=select_spectrum(standard,f'Standard: {standard_description}',STD_AP_HALF_WIDTH,SKY_OUTER_STD,standard_noise)
        del standard,standard_noise
        replacement=selected.get('standard_replacement')
        if replacement is None:
            standard_selection=selected
            annotate_extraction(standard_header,selected)
            break
        inputs.apply_standard(replacement)
        report('已更换标准星：'+inputs.standard_name+'（'+replacement['date']+'）')
    table=reference_data(inputs.standard_table);ref_wave=table[:,0]
    ref_flux=FNUR_ZERO*10**(-.4*table[:,1])*2.99792458e18/ref_wave**2
    extinction=np.loadtxt(EXTINCTION_FILE)
    response = None
    targets={}
    for info in science_infos:targets.setdefault(target_key(info.object),[]).append(info)
    products=[]
    for target_infos in targets.values():
        reference_info=target_infos[0]
        if reference_info.path==first_info.path:arc_path,bundle=first_arc,first_map
        else:arc_path,bundle=calibration_map(inputs.science_arcs[str(reference_info.path)],'Science: '+reference_info.object)
        wave_solution=bundle['solution'];arc_date=observing_day(local_frame(arc_path))
        records=[];extracted=[]
        reference_traces = None
        for exposure_index,info in enumerate(target_infos,1):
            exposure_label=f' [第 {exposure_index}/{len(target_infos)} 张]' if len(target_infos)>1 else ''
            title=product_base(info)+exposure_label
            report('预处理科学目标：'+info.object+exposure_label)
            image,header,noise=prepare_rectified(info,bundle,arc_path,DO_CRME_SCIENCE)
            header['OBJECT']=info.object or inputs.target_name
            header['SRCFILE']=(Path(info.path).name,'Original science frame')
            header['OBSNIGHT']=(observing_day(local_frame(info.path)),'Science observing night, YYYYMMDD')
            header['GRISM']=inputs.config.grism;header['SLIT']=inputs.config.slit
            header['STDNAME']=inputs.standard_name;header['STDFILE']=inputs.standard_table.name
            header['STDFITS']=Path(inputs.standard).name
            header['STDDATE']=(observing_day(star),'Standard observing night, YYYYMMDD')
            header['STDEXPT']=(star.exptime,'Standard exposure time, s')
            header['STDINFO']=standard_description
            header['FLATDATE']=inputs.flat_date;header['BIASDATE']=inputs.bias_date
            header['NBIAS']=len(inputs.bias)
            header['BIASMETH']=getattr(inputs,'bias_method','LAST10_DATE')
            header['FLATMETH']=getattr(inputs,'flat_method','RAW_COMBINE')
            for flat_path in inputs.flat:header['HISTORY']=f'Flat input: {Path(flat_path).name}'
            header['FLATCUT']=('16:00:00','Flat cutoff in archive clock')
            header['BIASBEG']=bias_infos[0].date_obs;header['BIASEND']=bias_infos[-1].date_obs
            for bias_path in inputs.bias:header['HISTORY']=f'Bias input: {Path(bias_path).name}'
            extraction_args = (image, f'Science: {title}', SCI_AP_HALF_WIDTH, SKY_OUTER_SCI, noise)
            selection = (select_spectrum(*extraction_args) if select_science is None
                         else select_science(*extraction_args, reference_traces=reference_traces))
            traces = sorted(selection.get('traces', [selection]), key=lambda item: item['reference_x'])
            centers = [item['reference_x'] for item in traces]
            if reference_traces is None:
                reference_traces = centers
            elif len(centers) != len(reference_traces):
                raise ValueError('同组曝光需要选取相同数量的谱迹。')
            for index, selected in enumerate(traces, 1):
                trace_header = header.copy()
                trace_title = title
                if len(traces) > 1:
                    trace_header['TRACENUM'] = (index, 'Spatial trace number, increasing detector X')
                    trace_header['NTRACES'] = (len(traces), 'Extracted traces in this exposure')
                    trace_title += f' [谱迹 {index}/{len(traces)}]'
                annotate_extraction(trace_header,selected)
                trace_header['STDEXTR']=standard_header['EXTRMETH']
                extracted.append((info,trace_header,selected,trace_title))
            del image,noise
        if response is None:
            report('按标准星位置的二维波长映射拟合响应')
            std_wave=wavelength_at(standard_map['solution'],standard_map['centers'])
            response=fit_sensitivity(std_wave,standard_selection['counts'],standard_header,ref_wave,ref_flux,extinction[:,0],extinction[:,1])
            if review_sensitivity is not None:response=review_sensitivity(response,standard_description)
            report('构建大气吸收模板')
            template=build_telluric_template(std_wave,standard_selection['counts']/float(standard_header['EXPTIME']),standard_header)
            print(template['reason'],flush=True)
        wave=wavelength_at(wave_solution,bundle['centers'])
        response_factor=10**response.evaluate(wave)
        widths=np.diff(wavelength_pixel_edges(wave))
        for info,header,selection,title in extracted:
            inputs.science_arcs[str(info.path)]=arc_path
            header['ARCDATE']=arc_date
            header['ARCFILE']=arc_path.name
            header['ARCEXTR']='REFERENCE_COLUMN';header['ARCHALF']=5
            header['STDARC']=standard_arc.name;header['STDARCD']=observing_day(local_frame(standard_arc));header['STDWAVE']='2D_MAP'
            header['WAVESHAR']=len(target_infos)>1
            header['WAVESCI']=(reference_info.path.name,'Wave reference')
            if len(target_infos)>1:header['HISTORY']=f'One reviewed 2D arc map shared by all {len(target_infos)} exposures of this target.'
            annotate_wavelength(header,wave_solution,wave)
            report('大气消光与流量定标：'+info.object)
            cps=atmospheric_counts(wave,selection['counts'],header,extinction)
            flux=cps/widths*response_factor
            response.annotate(header,wave)
            result=adjust_telluric(wave,flux,cps,selection,template,header,title)
            factor=atmospheric_counts(wave,np.ones(len(wave)),header,extinction)/widths*response_factor
            factor=np.divide(factor,result['transmission'],out=np.full_like(factor,np.nan),where=(result['quality']&1)==0)
            result['bands']=np.asarray([result['flux'],selection['unweighted_counts']*factor,selection['sky_counts']*factor,selection['error']*abs(factor)])
            h=result['header']
            for key,value in {'APCENTER':float(np.median(selection['trace']['x'])),'APHALF':selection['ap_half_width'],
                'SKYIN':selection['sky_inner'],'SKYOUT':selection['sky_outer'],'TRCRMS':selection['trace']['rms']}.items():h[key]=value
            h['SKYMODE']=selection.get('sky_mode','AUTO')
            h['SKYREG']=','.join(f'{lo:g}:{hi:g}' for lo,hi in selection.get('sky_regions',[]))
            h['APREFX']=selection.get('reference_x',float(np.median(selection['trace']['x'])))
            h['APREFY']=selection.get('reference_y',float(np.median(selection['trace']['y'])))
            h['APXOFF']=selection['trace'].get('manual_offset',0.)
            h['CENTERMD']=selection.get('center_mode','AUTO')
            for key in ['CLICKX','CLICKY']:
                if key in selection:h[key]=selection[key]
            records.append((info,wave,result,selection))
        grouped={}
        for record in records:
            info,_,result,_=record
            stem=final_spectrum_stem(result['header'],info.path)
            trace_number = result['header'].get('TRACENUM', 1)
            if trace_number > 1:
                stem += f'_trace{trace_number:02d}'
            grouped.setdefault(stem,[]).append(record)
        for stem,items in grouped.items():
            report((f'叠加 {len(items)} 张曝光并导出：' if len(items)>1 else '导出科学光谱：')+stem)
            saved_wave,saved_flux,path=save_science_products(stem,items,review_alignment,review_output)
            if view_final is not None:
                view_final(saved_wave,saved_flux,path.name)
        products.extend((wave,result) for _,wave,result,_ in records)
    return products


class Cancelled(RuntimeError):
    pass


def accepted_dialog(dialog,message):
    if dialog.exec_()!=QtWidgets.QDialog.Accepted:raise Cancelled(message)
    return dialog


_WORKFLOW_HOST = None


def window_geometry():
    screen=QtWidgets.QApplication.primaryScreen()
    area=screen.availableGeometry() if screen is not None else QtCore.QRect(0,0,1440,960)
    width=min(1180,max(720,int(area.width()*.86)))
    height=min(920,max(520,int(area.height()*.94)))
    return QtCore.QRect(area.center().x()-width//2,area.center().y()-height//2,width,height)


class BackRequested(RuntimeError):
    def __init__(self,index):self.index=index


def panel_navigation_state(panel):
    fields={
        'ExtractionWindow':('selection','reference_selection','signature','pointer','_manual_center','_manual_drag_started','_sky_cleared','background_comparison','showing_background_comparison','queued_traces','profile_expanded','profile_view','aperture_diagnostic'),
        'WavelengthWindow':('solution','error','line_pix','line_wave','active','auto_rejected','dirty','replacement'),
        'SensitivityWindow':('model','deleted','restored','dirty'),
        'TelluricWindow':('correction','signature'),
        'FinalSpectrumWindow':('individual_page',),
        'AlignmentWindow':('decisions',),
    }
    widgets={}
    for name,widget in vars(panel).items():
        if isinstance(widget,(QtWidgets.QSpinBox,QtWidgets.QDoubleSpinBox)):value=widget.value()
        elif isinstance(widget,QtWidgets.QLineEdit):value=widget.text()
        elif isinstance(widget,QtWidgets.QComboBox):value=widget.currentIndex()
        elif isinstance(widget,QtWidgets.QCheckBox) or isinstance(widget,QtWidgets.QPushButton) and widget.isCheckable():value=widget.isChecked()
        else:continue
        widgets[name]=(value,widget.isEnabled())
    return dict(kind=type(panel).__name__,widgets=widgets,
        fields=deepcopy({name:getattr(panel,name) for name in fields.get(type(panel).__name__,()) if hasattr(panel,name)}),
        limits=[(ax.get_xlim(),ax.get_ylim()) for ax in panel.figure.axes],
        status=panel.status.text(),adopt=panel.adopt.isEnabled())


def restore_panel_navigation(panel,state):
    if not state or state['kind']!=type(panel).__name__:return
    for name,(value,enabled) in state['widgets'].items():
        widget=getattr(panel,name,None)
        if widget is None:continue
        widget.blockSignals(True)
        if isinstance(widget,(QtWidgets.QSpinBox,QtWidgets.QDoubleSpinBox)):widget.setValue(value)
        elif isinstance(widget,QtWidgets.QLineEdit):widget.setText(value)
        elif isinstance(widget,QtWidgets.QComboBox):widget.setCurrentIndex(value)
        else:widget.setChecked(value)
        widget.setEnabled(enabled);widget.blockSignals(False)
    for name,value in deepcopy(state['fields']).items():setattr(panel,name,value)
    if isinstance(panel,ExtractionWindow):
        with QtCore.QSignalBlocker(panel.zoom_profile):panel.zoom_profile.setChecked(panel.profile_expanded)
        panel.zoom_profile.setText('返回抽谱总览' if panel.profile_expanded else '放大空间剖面')
        panel.profile_scale_controls.setVisible(panel.profile_expanded)
        panel.update_trace_buttons()
        panel.draw_preview()
    elif isinstance(panel,(WavelengthWindow,SensitivityWindow)):panel.draw()
    elif isinstance(panel,TelluricWindow):panel.draw_preview()
    elif isinstance(panel,FinalSpectrumWindow) and panel.individuals:panel.draw_individual_page()
    elif isinstance(panel,RectificationWindow):panel.draw_comparison()
    elif isinstance(panel,AlignmentWindow):panel.load_exposure()
    for ax,(xlim,ylim) in zip(panel.figure.axes,state['limits']):ax.set_xlim(xlim);ax.set_ylim(ylim)
    panel.status.setText(state['status']);panel.adopt.setEnabled(state['adopt']);panel.canvas.draw_idle()
    if isinstance(panel,ExtractionWindow) and panel.signature is None and panel.selection is not None and not panel._sky_cleared:
        panel.preview_timer.start(0)


class ReductionCache:
    """Bounded numerical cache; UI history stores compact results, never image frames."""
    def __init__(self):self.calibrations=OrderedDict();self.frames=OrderedDict();self.arc_fits={}
    @staticmethod
    def files(paths):
        corrections=file_corrections()
        return tuple((file_signature(p),tuple(sorted(corrections.get(correction_key(p),{}).items()))) for p in paths)
    def calibration(self,key,producer):
        if key not in self.calibrations:self.calibrations[key]=producer()
        self.calibrations.move_to_end(key)
        while len(self.calibrations)>6:self.calibrations.popitem(last=False)
        return self.calibrations[key]
    def frame(self,key,producer):
        if key not in self.frames:
            image,header,noise=producer();self.frames[key]=(image,header.copy(),noise)
        self.frames.move_to_end(key)
        while len(self.frames)>2:self.frames.popitem(last=False)
        image,header,noise=self.frames[key]
        return image,header.copy(),noise


class PlotWindow(QtWidgets.QDialog):
    """A workflow page; also usable as a standalone dialog for inspection/tests."""
    def __init__(self,title):
        super().__init__()
        self.setWindowTitle(title);self.setGeometry(window_geometry())
        self.setStyleSheet('QPushButton { min-height: 42px; padding: 0 14px; border: 1px solid #b9c0cb; border-radius: 6px; font-size: 14px; } '
            'QAbstractSpinBox { min-height: 28px; } QLineEdit { min-height: 28px; } QComboBox { min-height: 28px; } '
            'QPushButton:hover { background: #edf5ff; border-color: #7caee6; color: #174a81; } '
            'QPushButton:pressed { background: #dbeaff; } '
            'QPushButton:disabled { color: #8a939e; background: #e9edf2; } '
            'QPushButton[role="primary"] { background: #1684f8; color: white; border-color: #1684f8; } '
            'QPushButton[role="primary"]:disabled { background: #b4cce7; border-color: #b4cce7; color: #eff4fa; }')
        root=QtWidgets.QVBoxLayout(self);root.setContentsMargins(12,12,12,12);root.setSpacing(8)
        self.standard_details=QtWidgets.QLabel();self.standard_details.setWordWrap(True)
        self.standard_details.setTextFormat(QtCore.Qt.PlainText);self.standard_details.setTextInteractionFlags(QtCore.Qt.TextSelectableByMouse)
        self.standard_details.setStyleSheet('background: #edf4fc; color: #24476b; padding: 8px; border-radius: 5px;')
        root.addWidget(self.standard_details);self.standard_details.hide()
        self.layout=QtWidgets.QVBoxLayout();self.layout.setSpacing(8);root.addLayout(self.layout,1)
        self.figure=Figure(figsize=(11,7),dpi=100,constrained_layout=True)
        self.canvas=FigureCanvasQTAgg(self.figure)
        self.toolbar=NavigationToolbar2QT(self.canvas,self)
        self.layout.addWidget(self.toolbar);self.layout.addWidget(self.canvas,1)
        self.status=QtWidgets.QLabel();self.status.setWordWrap(True);self.status.setFixedHeight(58)
        root.addWidget(self.status)
        footer=QtWidgets.QWidget();footer.setFixedHeight(44)
        main_row=QtWidgets.QHBoxLayout(footer)
        main_row.setContentsMargins(0,0,0,0);main_row.setSpacing(10)
        self.action_row=QtWidgets.QHBoxLayout();self.action_row.setSpacing(8)
        main_row.addLayout(self.action_row);main_row.addStretch(1)
        self.navigation_back=False
        self.back_button=QtWidgets.QPushButton('返回上一步')
        self.back_button.clicked.connect(self.go_back);self.back_button.setEnabled(False)
        self.cancel_button=QtWidgets.QPushButton('取消')
        self.adopt=QtWidgets.QPushButton('采用并继续');self.adopt.setProperty('role','primary')
        for button,width in [(self.back_button,126),(self.cancel_button,100),(self.adopt,192)]:
            button.setFixedWidth(width);button.setAutoDefault(False);main_row.addWidget(button)
        self._primary_callback=self.accept;self._cancel_callback=self.reject
        self.adopt.clicked.connect(lambda:self._primary_callback());self.cancel_button.clicked.connect(lambda:self._cancel_callback())
        root.addWidget(footer)
        self.action_buttons={}

    def set_standard_details(self,details):
        self.standard_details.setText('标准星：'+details)
        self.standard_details.setVisible(bool(details))

    def go_back(self):
        self.navigation_back=True;self.reject()

    def set_primary(self,callback,text='采用并继续'):
        self._primary_callback=callback;self.adopt.setText(text)

    def buttons(self,items):
        for text,callback in items:
            button=QtWidgets.QPushButton(text);button.setAutoDefault(False)
            button.setMinimumWidth(112);button.clicked.connect(callback)
            self.action_row.addWidget(button);self.action_buttons[text]=button
        return self.action_buttons

    def exec_(self):
        if _WORKFLOW_HOST is not None:return _WORKFLOW_HOST.exec_panel(self)
        return super().exec_()


class SensitivityWindow(PlotWindow):
    """One shared sensfunc review: sensitivity and residuals (IRAF graphs=sr)."""
    def __init__(self,model,name):
        super().__init__(f'Sensfunc: {name}')
        self.set_standard_details(name)
        self.model=model;self.original=model;self.deleted=model.deleted.copy();self.restored=model.restored.copy();self.dirty=False
        row=QtWidgets.QHBoxLayout();row.addWidget(QtWidgets.QLabel('function: spline3；order（段数）'))
        self.order=QtWidgets.QSpinBox();self.order.setRange(1,100);self.order.setValue(model.requested_pieces)
        self.order.setFixedWidth(100);row.addWidget(self.order);row.addStretch(1)
        self.layout.insertLayout(1,row)
        self.axes=self.figure.subplots(2,1,sharex=True)
        self.buttons([('重新拟合 (F)',self.refit),('恢复自动结果',self.restore)])
        self.set_primary(self.confirm)
        self.order.valueChanged.connect(self.mark_dirty)
        self.canvas.mpl_connect('button_press_event',self.click)
        self.canvas.mpl_connect('key_press_event',self.key)
        self.draw()

    def mark_dirty(self,*_):
        self.dirty=True;self.adopt.setEnabled(False)
        self.status.setText('参数或点已更改；请先重新拟合，再采用。D 删除，U 恢复，F 重拟合；鼠标点击可切换点。')
        self.draw()

    def nearest(self,event):
        if event.inaxes not in self.axes or event.xdata is None or self.toolbar.mode:return None
        model=self.model
        y=-2.5*model.log_response if event.inaxes is self.axes[0] else -2.5*(model.log_response-model.evaluate(model.wave))
        points=event.inaxes.transData.transform(np.column_stack((model.wave,y)))
        distance=np.hypot(points[:,0]-event.x,points[:,1]-event.y)
        distance[~model.eligible]=np.inf
        index=int(np.argmin(distance))
        return index if distance[index]<20 else None

    def edit(self,event,deleted=None):
        index=self.nearest(event)
        if index is not None:
            if deleted is None:deleted=not (self.deleted[index] or not self.model.keep[index])
            self.deleted[index]=deleted;self.restored[index]=not deleted
            self.mark_dirty()

    def click(self,event):
        if event.button==1:self.edit(event)

    def key(self,event):
        if event.key in ('d','u'):self.edit(event,event.key=='d')
        elif event.key=='f':self.refit()

    def refit(self):
        try:
            new=fit_response_samples(self.model.wave,self.model.log_response,self.model.eligible,
                                     self.order.value(),self.deleted,self.restored)
        except ValueError as exc:
            self.dirty=True;self.adopt.setEnabled(False);self.status.setText(str(exc));return
        self.model=new;self.dirty=False;self.adopt.setEnabled(True);self.draw()

    def restore(self):
        self.model=self.original;self.deleted=self.original.deleted.copy();self.restored=self.original.restored.copy()
        self.order.blockSignals(True);self.order.setValue(self.original.requested_pieces);self.order.blockSignals(False)
        self.dirty=False;self.adopt.setEnabled(True);self.draw()

    def confirm(self):
        if not self.dirty:self.accept()

    def draw(self):
        m=self.model;grid=np.linspace(*EXTRACT_WAVE_RANGE,1000)
        for ax in self.axes:ax.clear()
        a,b=self.axes;mag=-2.5*m.log_response;residual=-2.5*(m.log_response-m.evaluate(m.wave))
        retained=m.keep&~self.deleted
        a.plot(grid,-2.5*m.evaluate(grid),color='tab:blue',label='Cubic spline / linear continuation')
        for mask,marker,color,label in [(retained,'+','black','Retained'),
                (m.eligible&~m.keep&~self.deleted,'x','tab:orange','Auto rejected'),
                (self.deleted,'x','red','Manually deleted'),(~m.eligible,'.','0.75','Excluded bands')]:
            a.plot(m.wave[mask],mag[mask],marker,ls='none',color=color,label=label)
            b.plot(m.wave[mask],residual[mask],marker,ls='none',color=color)
        for ax in self.axes:
            ax.axvspan(EXTRACT_WAVE_RANGE[0],m.lower,color='tab:orange',alpha=.12)
            ax.axvspan(m.upper,EXTRACT_WAVE_RANGE[1],color='tab:orange',alpha=.12)
            ax.grid(alpha=.15);ax.set_xlim(EXTRACT_WAVE_RANGE)
        a.set(ylabel='Sensitivity (mag)',title='Response fit: spline3');a.legend(fontsize=8)
        b.axhline(0,color='0.5',lw=.7);b.set(ylabel='Residual (mag)',xlabel='Wavelength (Angstrom)')
        if not self.dirty:
            reduced=f'；有效点不足，段数由 {m.requested_pieces} 降为 {m.pieces}' if m.pieces!=m.requested_pieces else ''
            self.status.setText(f'spline3，order={m.pieces}；保留 {m.keep.sum()} 点；RMS={m.rms_mag:.4f} mag{reduced}。'
                f'有效拟合范围 {m.lower:.1f}–{m.upper:.1f} Å；橙色区为局部线性外推。\n'
                '点击点切换删除/恢复，或 D 删除、U 恢复；F 重新拟合。改点后需重新拟合才能继续。批量目标共用本次响应。')
        self.canvas.draw_idle()


def choose_sensitivity(model,name):
    return accepted_dialog(SensitivityWindow(model,name),'响应拟合已取消。').model


def calibration_image_statistics(image):
    finite=np.asarray(image,dtype=np.float64)
    finite=finite[np.isfinite(finite)]
    if not finite.size:return None
    p1,p99=np.percentile(finite,[1,99])
    return dict(mean=float(np.mean(finite)),median=float(np.median(finite)),std=float(np.std(finite)),
                robust_std=mad_std(finite),p1=float(p1),p99=float(p99),
                minimum=float(np.min(finite)),maximum=float(np.max(finite)),count=int(finite.size))


class CalibrationsWindow(PlotWindow):
    def __init__(self,zero,perflat,inputs):
        super().__init__('定标图像：Zero 与 perFlat')
        self.inputs=inputs;self.replacement=None
        for ax,image,title in zip(self.figure.subplots(1,2),[zero,perflat],['Zero.fits','perFlat.fits']):
            low,high=safe_percentiles(image,(1,99.5))
            ax.imshow(image,origin='lower',aspect='equal',cmap='gray',vmin=low,vmax=high)
            ax.set(title=title,xlabel='Spatial pixel',ylabel='Dispersion pixel')
        self.buttons([('更换 Bias 日期',lambda:self.replace('bias')),('更换 Flat 日期',lambda:self.replace('flat'))])
        summary=calibration_image_statistics(zero)
        info=(f"Zero：平均值 {summary['mean']:.2f} ADU；像素波动 σ={summary['std']:.2f} ADU；"
              f"98% 像素范围 {summary['p1']:.2f}～{summary['p99']:.2f} ADU。\n") if summary else ''
        self.status.setText(info+f'Bias　{inputs.bias_date} · {len(inputs.bias)} 张　　 Flat　{inputs.flat_date} · {len(inputs.flat)} 张')

    def replace(self,kind):
        selection=choose_calibration_replacement(kind,self.inputs,'date')
        if selection is not None:self.replacement=dict(selection,kind=kind);self.accept()


def show_calibrations(zero,perflat,inputs):
    dialog=CalibrationsWindow(zero,perflat,inputs)
    return accepted_dialog(dialog,'定标图像检查已取消。').replacement


def compare_background_extractions(image,prepared,selection,manual_regions,inner,outer,window):
    """Change only sky regions: hold trace, aperture and detector pixels fixed."""
    results={};inner,outer=background_limits(selection,inner,outer)
    for name,regions in [('manual',manual_regions),('automatic',[(-outer,-inner),(inner,outer)])]:
        if list(regions)==list(selection['sky_regions']):results[name]=selection;continue
        base=preview_extraction(image,prepared,selection['reference_x'],aperture_limits(selection),inner,outer,window,
                                sky_regions=regions,trace_override=selection['trace'])
        results[name]=finish_horne_extraction(image,prepared,base)
    return {name:dict(result,sky_mode='MANUAL' if name=='manual' else 'AUTO') for name,result in results.items()}


class ExtractionWindow(PlotWindow):
    def __init__(self,image,title,aperture,sky_outer,prepared=None,initial_selection=None,auto_error=None,inputs=None,reference_traces=None):
        super().__init__(title)
        self.inputs=inputs;self.standard_replacement=None
        self.multi_button=None
        if inputs is not None and title.startswith('Standard:'):
            self.set_standard_details(standard_label(local_frame(inputs.standard)))
        self.queued_traces = []
        self.reference_traces = reference_traces
        self.background_comparison=None;self.showing_background_comparison=False
        self.image=image;self.prepared=prepared if prepared is not None else prepare_trace_data(image)
        self.selection=None;self.reference_selection=None;self.signature=None;self.pointer=None;self._manual_center=False
        self._sky_selector=None;self._manual_drag_started=False;self._sky_cleared=False
        self.profile_expanded=False;self.profile_view=None;self.aperture_diagnostic=None
        ny,nx=image.shape
        profile=self.prepared['profile'].copy()
        margin=min(TRACE_EDGE_MARGIN,max(0,nx//2-1))
        if margin:profile[:margin]=profile[-margin:]=np.nan
        initial=float(np.nanargmax(profile))
        self.preview_timer=QtCore.QTimer(self);self.preview_timer.setSingleShot(True)
        self.preview_timer.timeout.connect(self.preview);self.finished.connect(lambda _:self.preview_timer.stop())
        controls=QtWidgets.QHBoxLayout();controls.setSpacing(12)
        self.x=QtWidgets.QDoubleSpinBox();self.x.setRange(0,nx-1);self.x.setDecimals(2);self.x.setValue(initial)
        self.x.setToolTip('参考色散行的孔径中心；输入后自动更新，可进行小幅手动偏移。')
        self.lower=QtWidgets.QDoubleSpinBox();self.lower.setRange(-nx+1,-.1);self.lower.setDecimals(3);self.lower.setValue(-aperture)
        self.upper=QtWidgets.QDoubleSpinBox();self.upper.setRange(.1,nx-1);self.upper.setDecimals(3);self.upper.setValue(aperture)
        self.inner=QtWidgets.QSpinBox();self.inner.setRange(2,nx-1);self.inner.setValue(SKY_INNER)
        self.inner.setToolTip(f'自动背景与孔径至少间隔 {SKY_APERTURE_MIN_GAP:g} 像素；不足时保持背景宽度向外移动。')
        self.outer=QtWidgets.QSpinBox();self.outer.setRange(3,nx-1);self.outer.setValue(sky_outer)
        self.window=QtWidgets.QSpinBox();self.window.setRange(2,nx-1);self.window.setValue(LOCK_HALF_WINDOW)
        for label,widget in [('目标 x',self.x),('孔径下界',self.lower),('孔径上界',self.upper),('天空内界',self.inner),('天空外界',self.outer),('追迹半窗',self.window)]:
            group=QtWidgets.QWidget();pair=QtWidgets.QHBoxLayout(group);pair.setContentsMargins(0,0,0,0);pair.setSpacing(5)
            pair.addWidget(QtWidgets.QLabel(label));widget.setMinimumWidth(80);widget.setSizePolicy(QtWidgets.QSizePolicy.Expanding,QtWidgets.QSizePolicy.Fixed);widget.setKeyboardTracking(True);pair.addWidget(widget)
            group.setSizePolicy(QtWidgets.QSizePolicy.Expanding,QtWidgets.QSizePolicy.Fixed);controls.addWidget(group,1)
            widget.valueChanged.connect(self.dirty)
        self.layout.insertLayout(1,controls)
        sky_controls=QtWidgets.QHBoxLayout()
        sky_controls.setSpacing(6)
        self.manual_sky=QtWidgets.QPushButton('手动背景区');self.manual_sky.setCheckable(True)
        self.sky_text=QtWidgets.QLineEdit();self.sky_text.setPlaceholderText('手动背景范围（相对目标 x）')
        self.sky_text.setMinimumWidth(100)
        self.sky_text.setToolTip('相对谱迹中心的背景范围；开启手动背景区后可直接在空间剖面拖选。')
        self.sky_text.setEnabled(False);self.sky_text.textChanged.connect(self.dirty)
        self.sky_text.textEdited.connect(lambda _:setattr(self,'_manual_drag_started',True))
        self.manual_sky.toggled.connect(self.toggle_manual_sky)
        clear=QtWidgets.QPushButton('清空手动区');clear.setAutoDefault(False);clear.clicked.connect(self.clear_manual_sky)
        self.background_compare_button=QtWidgets.QPushButton('手动/自动对比图');self.background_compare_button.setCheckable(True)
        self.background_compare_button.clicked.connect(self.compare_backgrounds)
        automatic=QtWidgets.QPushButton('恢复自动结果');automatic.clicked.connect(self.restore_auto_result)
        self.zoom_profile=QtWidgets.QPushButton('放大空间剖面');self.zoom_profile.setCheckable(True)
        self.zoom_profile.toggled.connect(self.expand_profile)
        self.select_aperture=QtWidgets.QPushButton('拖选孔径');self.select_aperture.setCheckable(True)
        self.select_aperture.toggled.connect(self.aperture_edit_mode)
        for button,width in [(self.manual_sky,104),(clear,104),(self.background_compare_button,132),
                             (automatic,112),(self.zoom_profile,120),(self.select_aperture,96)]:
            button.setAutoDefault(False);button.setFixedHeight(44)
            button.setFixedWidth(width)
        for button in [self.manual_sky,self.background_compare_button,self.zoom_profile,self.select_aperture]:
            button.setStyleSheet('QPushButton:checked { background: #e6f1ff; color: #125da8; border-color: #1684f8; }')
        for widget in [self.sky_text,self.manual_sky,clear,self.background_compare_button,automatic,
                       self.zoom_profile,self.select_aperture]:sky_controls.addWidget(widget)
        sky_controls.setStretch(0,1);self.layout.insertLayout(2,sky_controls)
        self.profile_scale_controls=QtWidgets.QWidget()
        scales=QtWidgets.QHBoxLayout(self.profile_scale_controls);scales.setContentsMargins(0,0,0,0)
        scales.addStretch(1)
        self.profile_zoom_in=QtWidgets.QPushButton('放大尺度 ＋')
        self.profile_zoom_out=QtWidgets.QPushButton('缩小尺度 −')
        for button,factor in [(self.profile_zoom_in,.75),(self.profile_zoom_out,4/3)]:
            button.setAutoDefault(False);button.setFixedWidth(140)
            button.clicked.connect(lambda _,factor=factor:self.scale_profile(factor));scales.addWidget(button)
        self.layout.insertWidget(3,self.profile_scale_controls);self.profile_scale_controls.hide()
        actions=[('更新预览',self.preview)]
        if title.startswith('Science:'):
            actions.extend([('抽取多条谱线',self.queue_trace),('移除上一条',self.remove_queued_trace)])
        if inputs is not None and title.startswith('Standard:'):
            actions.append(('更换标准星',self.replace_standard))
        actions=self.buttons(actions);self.set_primary(self.confirm)
        self.adopt.setEnabled(False)
        self.multi_button = actions.get('抽取多条谱线')
        self.remove_trace_button = actions.get('移除上一条')
        self.canvas.mpl_connect('button_press_event',self.clicked)
        if initial_selection is None and auto_error is None:
            try:initial_selection=automatic_extraction(image,self.prepared,title,aperture,sky_outer)
            except (ValueError,RuntimeError) as exc:auto_error=str(exc)
        if initial_selection is not None:
            self.aperture_diagnostic=initial_selection.get('aperture_core')
            self.reference_selection=initial_selection
            lower,upper=aperture_limits(initial_selection)
            for widget,value in [(self.x,initial_selection['reference_x']),(self.window,initial_selection['trace_window']),
                                 (self.lower,lower),(self.upper,upper),
                                 (self.inner,int(initial_selection['sky_inner'])),(self.outer,int(initial_selection['sky_outer']))]:
                widget.blockSignals(True);widget.setValue(value);widget.blockSignals(False)
            try:
                if auto_error is not None:raise ValueError(auto_error)
                self.selection=(initial_selection if initial_selection.get('extraction_method')=='HORNE86'
                                else finish_horne_extraction(image,self.prepared,initial_selection))
                self.signature=self.values();self.adopt.setEnabled(True);self.extraction_status()
            except (ValueError,RuntimeError) as exc:self.status.setText('抽谱未完成：'+str(exc).replace('Horne86 ','')+'；请调整谱迹、孔径或背景。')
        else:self.status.setText(str(auto_error)+' 可在右上空间剖面点选。')
        self.automatic_defaults=self.values()[:5]
        self.automatic_selection=deepcopy(self.selection)
        self.update_trace_buttons()
        if reference_traces and len(reference_traces) > 1:
            self.extraction_status()
        self.draw_preview()


    def replace_standard(self):
        replacement=choose_standard_replacement(self.inputs)
        if replacement is not None:
            self.standard_replacement=replacement
            self.accept()

    def values(self):
        return (self.x.value(),(self.lower.value(),self.upper.value()),self.inner.value(),self.outer.value(),self.window.value(),
                self.manual_sky.isChecked(),self.sky_text.text() if self.manual_sky.isChecked() else '')

    def dirty(self):
        showing=self.showing_background_comparison;self.reset_background_comparison()
        if showing:self.draw_preview()
        self.signature=None;self.adopt.setEnabled(False)
        self.update_trace_buttons()
        if self.sender() is self.x:self.pointer=None;self._manual_center=True
        self.status.setText('参数已改变，正在自动更新预览…')
        self.preview_timer.start(180)

    def toggle_manual_sky(self,enabled):
        if enabled:self.select_aperture.setChecked(False)
        self.sky_text.setEnabled(enabled);self.inner.setEnabled(not enabled);self.outer.setEnabled(not enabled)
        self._manual_drag_started=False;self._sky_cleared=False
        if enabled and not self.sky_text.text():
            self.sky_text.setText(f'{-self.outer.value()}:{-self.inner.value()},{self.inner.value()}:{self.outer.value()}')
        self.dirty()
        if self.selection is not None:self.preview()
        else:self.draw_preview()

    def clear_manual_sky(self):
        self.reset_background_comparison()
        with QtCore.QSignalBlocker(self.select_aperture):self.select_aperture.setChecked(False)
        # Clear once without triggering a redundant extraction while enabling manual mode.
        self.preview_timer.stop();self.manual_sky.blockSignals(True);self.manual_sky.setChecked(True);self.manual_sky.blockSignals(False)
        self.sky_text.setEnabled(True);self.inner.setEnabled(False);self.outer.setEnabled(False)
        self.sky_text.blockSignals(True);self.sky_text.clear();self.sky_text.blockSignals(False)
        self.reference_selection=self.selection or self.reference_selection;self.selection=None;self.signature=None
        self._manual_drag_started=True;self._sky_cleared=True;self.adopt.setEnabled(False)
        self.draw_preview();self.status.setText('请在右上空间剖面拖拽至少一段背景；背景应避开目标孔径，合计至少10个像素。')

    def sky_dragged(self,left,right):
        if not self.manual_sky.isChecked() or self.toolbar.mode:return
        center=self.x.value()
        try:regions=parse_sky_regions(self.sky_text.text()) if self._manual_drag_started and self.sky_text.text().strip() else []
        except ValueError:regions=[]
        regions.append((min(left,right)-center,max(left,right)-center))
        try:validate_sky_gap((self.lower.value(),self.upper.value()),regions)
        except ValueError as exc:
            self.status.setText(str(exc));self.preview_timer.start(0);return
        self._manual_drag_started=True;self._sky_cleared=False
        self.sky_text.setText(','.join(f'{lo:.2f}:{hi:.2f}' for lo,hi in regions))

    def expand_profile(self,expanded):
        self.profile_expanded=expanded
        self.profile_view=None
        self.zoom_profile.setText('返回抽谱总览' if expanded else '放大空间剖面')
        self.profile_scale_controls.setVisible(expanded)
        if expanded:self.reset_background_comparison()
        self.draw_preview()

    def scale_profile(self,factor):
        if not self.profile_expanded or self.profile_ax is None:return
        xlo,xhi=self.profile_ax.get_xlim();ylo,yhi=self.profile_ax.get_ylim()
        mid=(xlo+xhi)/2
        width=float(np.clip((xhi-xlo)*factor,8,self.image.shape[1]-1))
        xlo=float(np.clip(mid-width/2,0,self.image.shape[1]-1-width))
        half=(yhi-ylo)*factor/2;ymid=(yhi+ylo)/2
        self.profile_ax.set_xlim(xlo,xlo+width)
        self.profile_ax.set_ylim(ymid-half,ymid+half)
        self.profile_view=(self.profile_ax.get_xlim(),self.profile_ax.get_ylim())
        self.canvas.draw_idle()

    def aperture_edit_mode(self,enabled):
        if enabled and self.manual_sky.isChecked():self.manual_sky.setChecked(False)
        self.draw_preview()

    def aperture_dragged(self,left,right):
        if self.toolbar.mode:return
        center=self.x.value();lower,upper=sorted((left-center,right-center))
        if not lower<0<upper:
            self.status.setText('请拖选包含红色中心线的孔径范围。');self.preview_timer.start(0);return
        for widget,value in [(self.lower,lower),(self.upper,upper)]:
            with QtCore.QSignalBlocker(widget):widget.setValue(value)
        self.dirty()

    def clicked(self,event):
        if event.button!=1 or event.inaxes is not self.profile_ax or event.xdata is None or self.toolbar.mode:
            return
        if self.manual_sky.isChecked() or self.select_aperture.isChecked():return
        y,_=extraction_reference(self.prepared)
        try:
            x,window=nearest_clicked_trace(self.prepared,float(event.xdata),float(y))
            trace=measure_trace(self.image,x,TRACE_STEP,window,TRACE_DEGREE,TRACE_EDGE_MARGIN,prepared=self.prepared)
            x=float(np.polyval(trace['coef'],y))
            (lower,upper),self.aperture_diagnostic=automatic_aperture(self.image,self.prepared,x,trace,return_details=True)
            values=[(self.x,x),(self.window,window),(self.lower,lower),(self.upper,upper)]
            if not self.manual_sky.isChecked():
                inner,outer=local_background_limits((lower,upper),self.aperture_diagnostic)
                values.extend([(self.inner,inner),(self.outer,outer)])
            for widget,value in values:
                widget.blockSignals(True);widget.setValue(value);widget.blockSignals(False)
            self.pointer=(float(event.xdata),float(y));self._manual_center=False
            self.preview()
        except Exception as exc:
            self.signature=None;self.selection=None;self.reference_selection=None;self.adopt.setEnabled(False);self.draw_preview();self.status.setText(str(exc))

    def extraction_status(self):
        selected=self.selection
        status = (f"已锁定 x≈{selected['reference_x']:.2f}，追迹 RMS={selected['trace']['rms']:.2f} px。"
                  "橙色为孔径，蓝色为背景区。" if selected is not None else '请在右上空间剖面点选谱迹。')
        if selected is not None and selected.get('missing_samples',0):
            status += f" 缺测 {selected['missing_samples']} 个色散采样点。"
        if selected is not None and selected.get('aperture_core'):
            status+=f" 紧致峰 FWHM≈{selected['aperture_core']['fwhm']:.1f} px。"
        if self.queued_traces:
            status += f' 已选 {len(self.queued_traces)} 条（绿线）。'
            if selected is not None and any(self.trace_in_background(selected, prior) or
                                            self.trace_in_background(prior, selected) for prior in self.queued_traces):
                status += ' 有背景区覆盖另一条谱迹，请检查背景设置。'
        if self.reference_traces and len(self.reference_traces) > 1:
            xs = '、'.join(f'{x:.1f}' for x in self.reference_traces)
            status += f' 请选与首张曝光对应的 {len(self.reference_traces)} 条谱迹（首张 x≈{xs}）。'
        self.status.setText(status)
        self.update_trace_buttons()

    @staticmethod
    def trace_in_background(selection, other):
        offset = other['trace']['x'] - selection['trace']['x']
        lower,upper=aperture_limits(other)
        return any(np.any((offset + upper >= lo) & (offset + lower <= hi))
                   for lo, hi in selection['sky_regions'])

    def update_trace_buttons(self):
        if self.multi_button is None:
            return
        current = self.selection is not None and self.signature == self.values()
        count = len(self.queued_traces) + 1
        expected = len(self.reference_traces) if self.reference_traces is not None else None
        self.adopt.setEnabled(current and (expected is None or count == expected))
        self.multi_button.setEnabled(current and (expected is None or count < expected))
        self.remove_trace_button.setVisible(bool(self.queued_traces))

    def validate_new_trace(self):
        current = self.selection
        if current is None or self.signature != self.values() or current.get('extraction_method') != 'HORNE86':
            return False
        try:validate_sky_gap(current,current['sky_regions'])
        except ValueError as exc:self.status.setText(str(exc));return False
        for previous in self.queued_traces:
            lower,upper=aperture_limits(current);plower,pupper=aperture_limits(previous)
            distance=current['trace']['x']-previous['trace']['x']
            if np.any((distance+upper>=plower)&(distance+lower<=pupper)):
                self.status.setText('这条谱迹与已选孔径重叠，请选择另一条谱迹或缩小孔径。')
                return False
        return True

    def queue_trace(self):
        if not self.validate_new_trace():
            return
        self.queued_traces.append(dict(self.selection, preview_values=self.values()))
        self.restore_next_trace_controls()
        self.status.setText(f'已选 {len(self.queued_traces)} 条（绿线）。请在右上图点选下一条谱迹，或修改「目标 x」。')

    def reset_trace_controls(self,values):
        """Restore aperture and sky controls without triggering previews or redraws."""
        self.preview_timer.stop()
        self.reset_background_comparison()
        for widget, value in zip((self.x,self.lower,self.upper,self.inner,self.outer,self.window),
                                 (values[0],*aperture_limits(values[1]),*values[2:5])):
            with QtCore.QSignalBlocker(widget):
                widget.setValue(value)
        with QtCore.QSignalBlocker(self.manual_sky), QtCore.QSignalBlocker(self.sky_text):
            self.manual_sky.setChecked(values[5]);self.sky_text.setText(values[6])
        self.sky_text.setEnabled(values[5])
        self.inner.setEnabled(not values[5]);self.outer.setEnabled(not values[5])
        self.pointer=None;self._manual_center=False;self._manual_drag_started=False;self._sky_cleared=False

    def restore_next_trace_controls(self):
        self.reset_trace_controls((self.x.value(),*self.automatic_defaults[1:],False,''))
        self.selection=self.reference_selection=self.signature=None
        self.update_trace_buttons()
        self.draw_preview()

    def remove_queued_trace(self):
        previous = self.queued_traces.pop()
        self.reset_trace_controls(previous.pop('preview_values'))
        self._manual_center = previous.get('center_mode') == 'MANUAL'
        self.selection = self.reference_selection = previous
        self.signature = self.values()
        self.draw_preview()
        self.extraction_status()

    def reset_background_comparison(self):
        self.background_comparison=None;self.showing_background_comparison=False
        self.background_compare_button.setChecked(False)

    def restore_auto_result(self):
        if self.queued_traces:
            self.restore_next_trace_controls()
            self.extraction_status()
            return
        self.reset_trace_controls((*self.automatic_defaults,False,''))
        self.aperture_diagnostic=None if self.automatic_selection is None else self.automatic_selection.get('aperture_core')
        if self.automatic_selection is not None:
            self.selection=deepcopy(self.automatic_selection);self.reference_selection=self.selection
            self.signature=self.values();self.adopt.setEnabled(True);self.draw_preview();self.extraction_status()
        else:self.preview()

    def compare_backgrounds(self):
        if not self.background_compare_button.isChecked():
            self.showing_background_comparison=False;self.draw_preview()
            if self.selection is not None:self.extraction_status()
            return
        try:
            regions=parse_sky_regions(self.sky_text.text())
            if self.signature!=self.values():self.preview()
            if self.selection is None or self.signature!=self.values():raise ValueError('请先完成当前抽谱预览。')
            if self.background_comparison is None:
                inner,outer,window=self.inner.value(),self.outer.value(),self.window.value()
                compute=lambda:compare_background_extractions(self.image,self.prepared,self.selection,regions,inner,outer,window)
                self.background_compare_button.setEnabled(False)
                self.background_comparison=(_WORKFLOW_HOST.run_background(compute,'生成手动与自动背景对比')
                                            if _WORKFLOW_HOST is not None else compute())
            self.showing_background_comparison=True;self.background_compare_button.setChecked(True);self.draw_preview()
            adopted='手动' if self.manual_sky.isChecked() else '自动'
            self.status.setText(f'相同谱迹和孔径，仅背景选区不同。当前采用{adopted}背景；再次点击“手动/自动对比图”返回抽谱视图。')
        except Cancelled:self.reset_background_comparison()
        except Exception as exc:
            self.reset_background_comparison();self.draw_preview()
            message='请先设置手动背景区，再查看对比。' if not self.sky_text.text().strip() else '对比未完成：'+str(exc).replace('Horne86 ','')
            self.status.setText(message)
        finally:self.background_compare_button.setEnabled(True)

    def draw_background_comparison(self):
        self.figure.clear();axes=self.figure.subplots(2,1,sharex=True,sharey=True)
        for ax,name,title,color in zip(axes,['manual','automatic'],
                ['Extraction preview - manual background','Extraction preview - automatic background'],['tab:blue','0.35']):
            selected=self.background_comparison[name]
            ax.plot(selected['trace']['y'],selected['counts'],color=color,lw=.8)
            ax.set(title=title,ylabel='Sky-subtracted counts');ax.grid(alpha=.12)
        axes[-1].set_xlabel('Dispersion pixel')
        self.profile_ax=None;self.image_ax=None;self.canvas.draw_idle()

    def preview(self):
        self.reset_background_comparison()
        self.preview_timer.stop();self.adopt.setEnabled(False)
        previous=self.selection or self.reference_selection
        try:
            values=self.values()
            regions=parse_sky_regions(values[6]) if values[5] else None
            same_trace=(previous is not None and np.isclose(values[0],previous['reference_x'],atol=.01,rtol=0)
                        and values[4]==previous['trace_window'])
            base=preview_extraction(self.image,self.prepared,*values[:5],sky_regions=regions,
                reference_x=values[0] if self._manual_center and not same_trace else None,
                trace_override=previous['trace'] if same_trace else None)
            if same_trace:
                base['trace']['manual_offset']=previous['trace'].get('manual_offset',0.)
                base['center_mode']=previous.get('center_mode','AUTO')
            if self.aperture_diagnostic is not None:
                base['aperture_core']=self.aperture_diagnostic
                auto_half=max(2.5,self.aperture_diagnostic['fwhm']*AUTO_APERTURE_FWHM)
                base['aperture_mode']='AUTO_CORE' if np.allclose(values[1],(-auto_half,auto_half),atol=.002,rtol=0) else 'MANUAL'
            if regions is None:
                for widget,value in [(self.inner,base['sky_inner']),(self.outer,base['sky_outer'])]:
                    with QtCore.QSignalBlocker(widget):widget.setValue(int(value))
            self.x.blockSignals(True);self.x.setValue(base['reference_x']);self.x.blockSignals(False)
            compute=lambda:finish_horne_extraction(self.image,self.prepared,base)
            selected=(_WORKFLOW_HOST.run_background(compute,'生成抽谱预览')
                      if _WORKFLOW_HOST is not None else compute())
            self.selection=selected;self.reference_selection=base;self.signature=self.values();self._sky_cleared=False
            if self.pointer:selected['CLICKX'],selected['CLICKY']=self.pointer
            self.draw_preview();self.adopt.setEnabled(True);self.extraction_status()
        except Cancelled:self.signature=None
        except Exception as exc:
            self.signature=None;self.draw_preview();self.status.setText('预览失败：'+str(exc).replace('Horne86 ','')+'；可继续修改当前选区。')

    def draw_preview(self):
        if (self.profile_expanded and len(self.figure.axes)==1
                and getattr(self,'profile_ax',None) in self.figure.axes):
            self.profile_view=(self.profile_ax.get_xlim(),self.profile_ax.get_ylim())
        if self._sky_selector is not None:self._sky_selector.disconnect_events()
        self._sky_selector=None
        if self.showing_background_comparison and self.background_comparison is not None:
            self.draw_background_comparison();return
        self.figure.clear();grid=self.figure.add_gridspec(2,2,width_ratios=[1.05,1])
        self.image_ax=self.figure.add_subplot(grid[:,0]);self.profile_ax=self.figure.add_subplot(grid[0,1]);counts_ax=self.figure.add_subplot(grid[1,1])
        lo,hi=safe_percentiles(self.image,(1,99.7))
        self.image_ax.imshow(self.image,origin='lower',aspect='equal',cmap='gray',vmin=lo,vmax=hi)
        self.image_ax.set(xlabel='Spatial x (trimmed, zero based)',ylabel='Dispersion pixel',title='Selected trace (reference image)')
        reference_y,reference_profile=aperture_profile(self.image,self.prepared)
        self.profile_ax.plot(reference_profile,color='0.3',lw=.8)
        self.image_ax.axhline(reference_y,color='0.6',ls=':',lw=.7)
        self.profile_ax.set(xlabel='Spatial x',ylabel='Spatial profile',title=f'Interactive Window')
        for previous in self.queued_traces:
            trace = previous['trace']
            self.image_ax.plot(trace['x'],trace['y'],color='tab:green',lw=1)
            self.profile_ax.axvline(previous['reference_x'],color='tab:green',lw=1)
        selected=self.selection or self.reference_selection
        if selected:
            t=selected['trace'];lower,upper=aperture_limits(selected);si=selected['sky_inner'];so=selected['sky_outer']
            self.image_ax.plot(t['x'],t['y'],color='tab:red',lw=1)
            self.image_ax.fill_betweenx(t['y'],t['x']+lower,t['x']+upper,color='tab:orange',alpha=.3)
            lower,upper=self.lower.value(),self.upper.value()
            if self._sky_cleared:regions=[]
            elif self.manual_sky.isChecked():
                try:regions=parse_sky_regions(self.sky_text.text())
                except ValueError:regions=[]
            else:regions=[(-self.outer.value(),-self.inner.value()),(self.inner.value(),self.outer.value())]
            for left,right in regions:self.image_ax.fill_betweenx(t['y'],t['x']+left,t['x']+right,color='tab:blue',alpha=.2)
            center=self.x.value();self.profile_ax.axvline(center,color='tab:red')
            self.profile_ax.axvspan(center+lower,center+upper,color='tab:orange',alpha=.3)
            for left,right in regions:self.profile_ax.axvspan(center+left,center+right,color='tab:blue',alpha=.2)
            if self.selection is not None and not self._sky_cleared:
                counts_ax.plot(t['y'],self.selection['counts'],color='tab:blue',lw=.8)
                if self.signature is None:counts_ax.set_title('Previous valid extraction')
        if self.selection is None or self._sky_cleared:
            message='Select a new background region' if self._sky_cleared else 'No valid extraction'
            counts_ax.text(.5,.5,message,ha='center',transform=counts_ax.transAxes)
        counts_ax.set(xlabel='Dispersion pixel',ylabel='Sky-subtracted counts',
            title='Previous valid extraction' if self.selection is not None and self.signature is None else 'Extraction preview')
        if self.manual_sky.isChecked():
            self.profile_ax.set_title('Drag to select background; offsets follow the trace')
            self._sky_selector=SpanSelector(self.profile_ax,self.sky_dragged,'horizontal',minspan=1,button=1,useblit=False,props=dict(facecolor='tab:blue',alpha=.25))
        elif self.select_aperture.isChecked():
            self.profile_ax.set_title('Drag across the center to set aperture')
            self._sky_selector=SpanSelector(self.profile_ax,self.aperture_dragged,'horizontal',minspan=1,button=1,useblit=False,props=dict(facecolor='tab:orange',alpha=.25))
        if self.profile_expanded:
            self.image_ax.remove();counts_ax.remove()
            self.profile_ax.set_subplotspec(self.figure.add_gridspec(1,1)[0])
            center=self.x.value()
            radius=max(40,self.outer.value()*1.15)
            self.profile_ax.set_xlim(max(0,center-radius),min(self.image.shape[1]-1,center+radius))
            visible=reference_profile[max(0,int(center-radius)):min(len(reference_profile),int(center+radius)+1)]
            lo,hi=safe_percentiles(visible,(0,100))
            self.profile_ax.set_ylim(lo-.05*(hi-lo),hi+.1*(hi-lo))
            if self.profile_view is not None:
                self.profile_ax.set_xlim(self.profile_view[0]);self.profile_ax.set_ylim(self.profile_view[1])
        self.canvas.draw_idle()

    def confirm(self):
        if self.validate_new_trace() and self.adopt.isEnabled():
            self.accept()


def choose_spectrum(image,title,aperture,sky_outer,prepared=None,initial_selection=None,auto_error=None,inputs=None,reference_traces=None):
    dialog=accepted_dialog(ExtractionWindow(image,title,aperture,sky_outer,prepared,initial_selection,auto_error,inputs,reference_traces),
                           '选谱已取消，处理停止。')
    if dialog.standard_replacement is not None:return {'standard_replacement':dialog.standard_replacement}
    if dialog.queued_traces:
        return {'traces':[{key:value for key,value in trace.items() if key != 'preview_values'}
                          for trace in [*dialog.queued_traces,dialog.selection]]}
    return dialog.selection


class TelluricWindow(PlotWindow):
    def __init__(self,wave,flux,cps,selection,template,header,title,automatic=None):
        super().__init__(f'Telluric: {title}')
        self.set_standard_details(header.get('STDINFO',''))
        self.preview_axes=None;self.preview_lines=None;self.preview_after=None
        self.canvas.setFocusPolicy(QtCore.Qt.StrongFocus)
        self.canvas.mpl_connect('scroll_event',self.scroll_view)
        self.canvas.mpl_connect('key_press_event',self.key_view)
        self.canvas.mpl_connect('button_press_event',lambda event:self.canvas.setFocus())
        self.wave,self.flux,self.cps=wave,flux,cps
        self.selection,self.template,self.header=selection,template,header
        self.automatic=automatic if automatic is not None else fit_telluric(wave,flux,selection['counts'],selection['error'],template,float(header['AIRMASS']))
        self.correction=None;self.signature=None
        self.preview_timer=QtCore.QTimer(self);self.preview_timer.setSingleShot(True)
        self.preview_timer.timeout.connect(self.preview)
        self.finished.connect(lambda _:self.preview_timer.stop())
        controls=QtWidgets.QHBoxLayout()
        self.scale=QtWidgets.QDoubleSpinBox();self.scale.setRange(0,10);self.scale.setDecimals(4);self.scale.setSingleStep(.2)
        self.shift=QtWidgets.QDoubleSpinBox();self.shift.setRange(-20,20);self.shift.setDecimals(3);self.shift.setSingleStep(1.)
        for label,widget in [('整体 scale',self.scale),('整体 shift / pixel（IRAF）',self.shift)]:
            group=QtWidgets.QWidget();pair=QtWidgets.QHBoxLayout(group);pair.setContentsMargins(0,0,0,0);pair.setSpacing(6)
            pair.addWidget(QtWidgets.QLabel(label));widget.setFixedWidth(145);pair.addWidget(widget);controls.addWidget(group);widget.valueChanged.connect(self.dirty)
        controls.addStretch(1)
        self.full=QtWidgets.QCheckBox('显示全谱');self.full.toggled.connect(lambda checked:self.draw_preview(reset_view=True));controls.addWidget(self.full)
        self.layout.insertLayout(1,controls)
        self.buttons([('更新预览',self.preview),('恢复自动结果',self.restore)])
        self.set_primary(self.confirm)
        self.restore()

    def values(self):return (self.shift.value(),self.scale.value())

    def dirty(self):
        self.signature=None;self.adopt.setEnabled(False)
        self.status.setText('参数已改变，正在自动更新预览；整条模板共用一组 shift 和 scale。')
        self.preview_timer.start(180)

    def load_fit(self,fit):
        self.preview_timer.stop()
        self.correction=apply_telluric(self.wave,self.flux,self.template,self.header,fit)
        for widget,value in [(self.shift,float(fit.get('shift_pix',0))),(self.scale,float(fit.get('scale',1)) if fit['usable'] or fit.get('manual') else 0.)]:
            widget.blockSignals(True);widget.setValue(value);widget.blockSignals(False)
        self.signature=self.values();self.adopt.setEnabled(True);self.draw_preview()
        mode='手动' if fit.get('manual') else '自动'
        note=fit.get('reason','')
        if not fit['usable']:
            note+=('；scale=0，当前未修正，shift 不会改变曲线。' if self.scale.value()==0 else '；当前模板没有足够的有效覆盖，未进行吸收修正。')
        else:
            transmission=self.correction['transmission'];change=np.max(np.abs(1/np.maximum(transmission,TELLURIC_MIN_TRANSMISSION)-1))*100
            note+=f"；最低透过率={np.min(transmission):.3f}，最大相对修正约 {change:.1f}%"
        if self.template.get('skipped_ranges'):note+='；未修正波段：'+','.join(f'{lo:g}-{hi:g} A' for lo,hi in self.template['skipped_ranges'])
        self.status.setText(f"{mode}：shift={self.shift.value():.3f} pixel，scale={self.scale.value():.4f}。{note} 正 shift 按 IRAF J(x+dx) 向蓝端移；输入后自动更新。滚轮缩放；A 看吸收带，F 看全谱。")

    def restore(self):self.load_fit(self.automatic)

    def preview(self):
        try:
            shift,scale=self.values()
            fit=fit_telluric(self.wave,self.flux,self.selection['counts'],self.selection['error'],self.template,float(self.header['AIRMASS']),fixed={'shift_pix':shift,'scale':scale})
            self.load_fit(fit)
        except Exception as exc:
            self.signature=None;self.adopt.setEnabled(False);self.status.setText(str(exc))

    def full_view(self):
        exported=self.wave[np.isfinite(self.wave)&(self.wave>=EXTRACT_WAVE_RANGE[0])&(self.wave<=EXTRACT_WAVE_RANGE[1])]
        return spectrum_view_limits(exported)

    def default_view(self):
        if self.full.isChecked():return self.full_view()
        lo=max(TELLURIC_VIEW_RANGE[0],EXTRACT_WAVE_RANGE[0])
        hi=min(TELLURIC_VIEW_RANGE[1],EXTRACT_WAVE_RANGE[1])
        return (lo,hi) if lo<hi else EXTRACT_WAVE_RANGE

    def scale_visible_y(self):
        lo,hi=self.preview_axes[0].get_xlim()
        mask=(self.wave>=lo)&(self.wave<=hi)
        finite=np.r_[self.cps[mask],self.preview_after[mask]]
        finite=finite[np.isfinite(finite)]
        if finite.size:
            bottom,top=float(finite.min()),float(finite.max())
            pad=.08*(top-bottom) if top>bottom else 1.
            self.preview_axes[0].set_ylim(bottom-pad,top+pad)

    def draw_preview(self,reset_view=False):
        if self.correction is None:return
        self.preview_after=np.divide(self.cps,self.correction['transmission'],out=np.full_like(self.cps,np.nan),where=(self.correction['quality']&1)==0)
        initial=self.preview_axes is None
        if initial:
            self.preview_axes=self.figure.subplots(2,1,sharex=True,sharey=True)
            self.preview_lines=[]
            for ax,color,title in zip(self.preview_axes,['0.4','tab:orange'],['Before telluric correction','After telluric correction']):
                for lo,hi in TELLURIC_RANGES:ax.axvspan(lo,hi,color='tab:blue',alpha=.06)
                line,=ax.plot(self.wave,np.full_like(self.wave,np.nan),color=color,lw=.85)
                self.preview_lines.append(line)
                ax.set(title=title,ylabel='Extracted counts / s')
            self.preview_axes[1].set_xlabel('Wavelength (Angstrom)')
        exported=(self.wave>=EXTRACT_WAVE_RANGE[0])&(self.wave<=EXTRACT_WAVE_RANGE[1])
        self.preview_lines[0].set_ydata(np.where(exported,self.cps,np.nan))
        self.preview_lines[1].set_ydata(np.where(exported,self.preview_after,np.nan))
        if initial or reset_view:self.preview_axes[0].set_xlim(self.default_view())
        self.scale_visible_y()
        if initial or reset_view:
            self.toolbar.update();self.toolbar.push_current()
        self.canvas.draw_idle()

    def scroll_view(self,event):
        if self.preview_axes is None or event.inaxes not in self.preview_axes or event.xdata is None:return
        lo,hi=self.preview_axes[0].get_xlim()
        full_lo,full_hi=self.full_view()
        step=event.step if event.step else (1 if event.button=='up' else -1)
        span=np.clip((hi-lo)*(.75 if step>0 else 1/.75),min(30.,full_hi-full_lo),full_hi-full_lo)
        left=event.xdata-(event.xdata-lo)*span/(hi-lo)
        left=np.clip(left,full_lo,full_hi-span)
        self.preview_axes[0].set_xlim(left,left+span)
        self.full.blockSignals(True);self.full.setChecked(False);self.full.blockSignals(False)
        self.scale_visible_y();self.toolbar.push_current();self.canvas.draw_idle()

    def key_view(self,event):
        if event.key not in ['a','A','f','F']:return
        self.full.blockSignals(True);self.full.setChecked(event.key.lower()=='f');self.full.blockSignals(False)
        self.draw_preview(reset_view=True)

    def confirm(self):
        if self.correction is not None and self.signature==self.values():self.accept()


def adjust_absorption(wave,flux,cps,selection,template,header,title,automatic=None):
    return accepted_dialog(TelluricWindow(wave,flux,cps,selection,template,header,title,automatic),
                           '吸收线调节已取消，尚未保存该曝光。').correction


def spectrum_view_limits(wave,padding=50.):
    finite=np.asarray(wave,dtype=float);finite=finite[np.isfinite(finite)]
    if not finite.size:raise ValueError('没有有效波长可供显示。')
    return float(finite.min()-padding),float(finite.max()+padding)


class AlignmentWindow(PlotWindow):
    """One coadd review, with explicit manual/exclude decisions for uncertain shifts."""
    def __init__(self,records,solutions):
        super().__init__('曝光对齐：'+records[0][2]['header'].get('OBJECT',''))
        self.set_standard_details(records[0][2]['header'].get('STDINFO',''))
        self.records=records;self.solutions=solutions
        self.decisions=[dict(mode='auto' if fit['usable'] else 'pending',shift_A=fit['shift_A'] if fit['usable'] and abs(fit['lag_pix'])>=.05 else 0.) for fit in solutions]
        row=QtWidgets.QHBoxLayout();self.exposure=QtWidgets.QComboBox()
        for i,(info,_,_,_) in enumerate(records[1:],1):self.exposure.addItem(f'第{i+1}张：{info.path.name}',i)
        row.addWidget(self.exposure,1);self.mode=QtWidgets.QComboBox()
        for text,key in [('待确认','pending'),('自动对齐','auto'),('手动对齐','manual'),('不参与叠加','exclude')]:self.mode.addItem(text,key)
        row.addWidget(self.mode);row.addWidget(QtWidgets.QLabel('波长修正 / Å'))
        self.shift=QtWidgets.QDoubleSpinBox();self.shift.setRange(-1000,1000);self.shift.setDecimals(3)
        self.shift.setSingleStep(float(np.median(np.diff(records[0][1])))/10);row.addWidget(self.shift)
        self.full=QtWidgets.QCheckBox('显示全谱');row.addWidget(self.full);self.layout.insertLayout(1,row)
        self.message=QtWidgets.QLabel();self.message.setWordWrap(True);self.layout.insertWidget(2,self.message)
        self.axes=self.figure.subplots(2,1,sharex=True)
        self.exposure.currentIndexChanged.connect(self.load_exposure);self.mode.currentIndexChanged.connect(self.changed);self.shift.valueChanged.connect(self.changed);self.full.toggled.connect(self.draw)
        self.buttons([('恢复自动结果',self.reset)])
        self.set_primary(self.confirm)
        pending=next((i for i,d in enumerate(self.decisions[1:]) if d['mode']=='pending'),0);self.exposure.setCurrentIndex(pending);self.load_exposure()
    def load_exposure(self,*_):
        i=self.exposure.currentData();d=self.decisions[i];fit=self.solutions[i]
        self.mode.blockSignals(True);self.shift.blockSignals(True)
        self.mode.setCurrentIndex(self.mode.findData(d['mode']));self.shift.setValue(d['shift_A'])
        self.mode.model().item(self.mode.findData('auto')).setEnabled(fit['usable'])
        self.shift.setEnabled(d['mode']=='manual');self.mode.blockSignals(False);self.shift.blockSignals(False)
        origin='目标谱线' if fit['method']=='SCIENCE' else '天光线'
        self.message.setText(f"参考：{self.records[0][0].path.name}；自动检测：{origin}，修正 {fit['shift_A']:+.3f} Å，{fit['reason']}。")
        self.draw();self.update_status()
    def changed(self,*_):
        i=self.exposure.currentData();mode=self.mode.currentData();fit=self.solutions[i]
        value=self.shift.value() if mode=='manual' else fit['shift_A'] if fit['usable'] and abs(fit['lag_pix'])>=.05 else 0.
        self.decisions[i]=dict(mode=mode,shift_A=value)
        self.shift.blockSignals(True);self.shift.setValue(value);self.shift.setEnabled(mode=='manual');self.shift.blockSignals(False)
        self.draw(preserve=True);self.update_status()
    def update_status(self):
        pending=[str(i+1) for i,d in enumerate(self.decisions) if d['mode']=='pending']
        self.adopt.setEnabled(not pending)
        self.status.setText('第 '+', '.join(pending)+' 张的偏移未可靠测出，请选择手动对齐或不参与叠加。' if pending else '以第一张为参考。正修正向红端移动；单张 FITS/DAT 保留原波长，偏移仅用于合成。')
    def reset(self):
        i=self.exposure.currentData();fit=self.solutions[i]
        self.decisions[i]=dict(mode='auto' if fit['usable'] else 'pending',shift_A=fit['shift_A'] if fit['usable'] and abs(fit['lag_pix'])>=.05 else 0.)
        self.load_exposure()
    def draw(self,*_,preserve=False):
        previous=self.axes[0].get_xlim() if preserve and self.axes[0].lines else None
        i=self.exposure.currentData();fit=self.solutions[i];d=self.decisions[i]
        _,rw,rr,rs=self.records[0];_,w,result,sel=self.records[i]
        sky=fit['method']=='SKY';a=np.asarray(rs['sky_counts'] if sky else rr['flux']);b=np.asarray(sel['sky_counts'] if sky else result['flux'])
        def normalized(values):
            finite=np.isfinite(values);scale=np.median(abs(values[finite])) if finite.any() else 1.
            return values/max(float(scale),np.finfo(float).tiny)
        a,b=normalized(a),normalized(b)
        good=np.isfinite(a)&(rw>rw[0]+100)&(rw<rw[-1]-100)&~range_mask(rw,TELLURIC_RANGES)
        peaks=abs(np.nan_to_num(a)-median_filter(np.nan_to_num(a),size=41));peaks[~good]=-np.inf
        center=float(rw[np.argmax(peaks)]) if good.any() else float(np.median(rw))
        limits=(float(min(rw)),float(max(rw))) if self.full.isChecked() else (center-180,center+180)
        if previous is not None:limits=previous
        correction=0. if d['mode']=='exclude' else d['shift_A']
        for ax,shift,title in zip(self.axes,[0.,correction],['Before alignment','After alignment']):
            ax.clear();ax.plot(rw,a,color='black',lw=.8,label='Reference exposure 1');ax.plot(w+shift,b,color='tab:orange',lw=.8,label=f'Exposure {i+1}')
            ax.set(title=title,xlabel='Wavelength (Angstrom)',ylabel='Normalized counts' if sky else 'Normalized flux',xlim=limits);ax.legend(fontsize=9);ax.grid(alpha=.15)
        self.canvas.draw_idle()
    def confirm(self):
        self.update_status()
        if self.adopt.isEnabled():self.accept()


def show_alignment(records,solutions):
    return accepted_dialog(AlignmentWindow(records,solutions),'曝光对齐已取消。').decisions


def validate_output_stem(name):
    name = str(name).strip()
    if name.lower().endswith(('.fits', '.dat')):
        name = name.rsplit('.', 1)[0].rstrip()
    if (not name or name.startswith('.') or len(name.encode('utf-8')) > 200
            or any(char in '/\\:*?"<>|' or ord(char) < 32 for char in name)):
        raise ValueError('请输入有效的文件名，不含目录或特殊符号。')
    return name


class FinalSpectrumWindow(PlotWindow):
    def __init__(self,wave,flux,title,header=None,individuals=None):
        super().__init__(title)
        path=OUT_DIR/title
        self.pending_output = header is not None
        self.output_stem = path.stem
        self.chosen_stem = None
        if header is None:
            header=fits.getheader(path) if path.is_file() else fits.Header()
        self.set_standard_details(header.get('STDINFO',''))
        count=int(header.get('NSPEC',header.get('NCOMBINE',1)));self.individuals=[];self.diagnostic=None
        if individuals is not None:
            self.individuals = individuals
        for index in range(1,count+1) if count>1 and individuals is None else []:
            filename=header.get(f'SPEC{index:04d}')
            if filename and header.get('FILEESC') == 'URLUTF8':
                filename = unquote(filename)
            if not filename or Path(filename).name!=filename:
                raise ValueError('叠加结果缺少单帧光谱路径，请重新导出该目标。')
            data,h=fits.getdata(path.parent/filename,header=True)
            data=np.asarray(data).reshape(-1,np.shape(data)[-1])[0]
            w=h['CRVAL1']+(np.arange(len(data))+1-h.get('CRPIX1',1))*h.get('CDELT1',h.get('CD1_1'))
            self.individuals.append(dict(wave=w,flux=np.asarray(data),name=filename))
        limits=spectrum_view_limits(wave)
        unit='Flux (erg s$^{-1}$ cm$^{-2}$ A$^{-1}$)'
        if not self.individuals:
            ax=self.figure.subplots();ax.plot(wave,flux,color='tab:blue',lw=.8)
            ax.set(xlabel='Wavelength (Angstrom)',ylabel=unit,title='Final calibrated spectrum',xlim=limits)
            self.status.setText('最终科学 FITS 和同名两列 DAT 已保存；采用后进入下一目标或完成。')
        else:
            layout=self.figure.add_gridspec(2,2,width_ratios=[1,1.15],height_ratios=[1,1],wspace=.12,hspace=.18)
            self.individual_axes=[self.figure.add_subplot(layout[row,0]) for row in range(2)]
            self.individual_page=0;self.individual_limits=limits
            colors=[f'C{i%10}' for i in range(count)]
            combined=self.figure.add_subplot(layout[0,1]);combined.plot(wave,flux,color='black',lw=.8)
            combined.set(title=f'Combined spectrum ({header.get("NCOMBINE",count)} exposures)',ylabel=unit,xlim=limits)
            combined.set_xlabel('Wavelength (Angstrom)')
            ax=self.figure.add_subplot(layout[1,1])
            d=self.diagnostic=spectrum_snr_comparison(self.individuals,(wave,flux))
            for index,color in enumerate(colors+['black']):
                name=f'Exp {index+1}' if index<count else 'Combined'
                value=d['median'][index];label=f'{name}: median {value:.1f}' if np.isfinite(value) else name+': unavailable'
                ax.plot(d['wave'],d['snr'][index],'.-',color=color,lw=1.8 if index==count else 1.,label=label)
            ax.set(title='S/N comparison (empirical DER_SNR)',xlabel='Wavelength (Angstrom)',ylabel='Estimated S/N',xlim=limits)
            ax.grid(alpha=.18);ax.legend(fontsize=8,loc='best')
            if not len(d['wave']):
                ax.text(.5,.5,'Insufficient common valid data\nfor a reliable S/N estimate',ha='center',va='center',transform=ax.transAxes)
            gains='；'.join(f'#{i+1}: {gain:.2f}×' if np.isfinite(gain) else f'#{i+1}: 无法估计' for i,gain in enumerate(d['gain']))
            self.status.setText(f'已保存 {count} 组单帧 FITS/DAT；{header.get("NCOMBINE",count)} 张参与合成。叠加/单帧 S/N：{gains}。\n'
                f'S/N 为经验估计：共同采样 {d["step"]:.2f} Å，{d["window"]:.0f} Å 窗口；谱线结构及相关噪声会影响估计。')
            alignment='；'.join(f'#{j}: '+('参考' if header.get(f'ALQ{j:04d}')=='REFERENCE' else '未参与叠加' if header.get(f'ALQ{j:04d}')=='EXCLUDED' else '未可靠检测，未移动' if header.get(f'ALQ{j:04d}')=='UNRELIABLE' else f"{header.get(f'ALS{j:04d}',0.):+.2f} Å") for j in range(1,count+1))
            self.status.setText(self.status.text()+'\n对齐修正：'+alignment)
            if count>2:
                self.buttons([('上一组单帧',lambda:self.change_individual_page(-1)),
                              ('下一组单帧',lambda:self.change_individual_page(1))])
            self.draw_individual_page()
        if self.pending_output:
            if count>1:
                self.status.setText(self.status.text().replace('已保存', '将保存', 1))
            else:
                self.status.setText('采用后保存 FITS 和同名 DAT，可在保存前更改文件名。')
            self.buttons([('更改文件名并保存',self.choose_output_name)])
            self.set_primary(self.accept,'保存并继续')

    def choose_output_name(self):
        name, accepted = QtWidgets.QInputDialog.getText(
            self, '更改文件名并保存', '文件名（FITS 和 DAT 共用）', text=self.output_stem
        )
        if not accepted:
            return
        try:
            stem = validate_output_stem(name)
            names = [stem] + [f'{stem}_exp{i:02d}' for i in range(1, len(self.individuals) + 1)]
            if stem != self.output_stem and any(
                os.path.lexists(OUT_DIR / f'{item}.{suffix}')
                for item in names for suffix in ('fits', 'dat')
            ):
                raise ValueError('这个文件名已有 FITS 或 DAT，请换一个名字。')
        except ValueError as error:
            QtWidgets.QMessageBox.warning(self, '无法保存', str(error))
            return
        self.chosen_stem = stem
        self.accept()


    def draw_individual_page(self):
        count=len(self.individuals);begin=self.individual_page*2
        for row,ax in enumerate(self.individual_axes):
            ax.clear();index=begin+row;ax.set_visible(index<count)
            if index>=count:continue
            item=self.individuals[index]
            ax.plot(item['wave'],item['flux'],color=f'C{index%10}',lw=.7)
            ax.set(title=f'Exposure {index+1}/{count}: {item["name"]}',ylabel='Flux',
                   xlabel='Wavelength (Angstrom)',xlim=self.individual_limits)
            ax.title.set_fontsize(9)
        if count>2:
            self.figure.suptitle(f'Individual exposures {begin+1}–{min(begin+2,count)} of {count}',fontsize=11)
            self.action_buttons['上一组单帧'].setEnabled(begin>0)
            self.action_buttons['下一组单帧'].setEnabled(begin+2<count)
        self.canvas.draw_idle()

    def change_individual_page(self,direction):
        self.individual_page=int(np.clip(self.individual_page+direction,0,(len(self.individuals)-1)//2))
        self.draw_individual_page()


def show_final(wave,flux,title,header=None,individuals=None):
    return accepted_dialog(FinalSpectrumWindow(wave,flux,title,header,individuals),'最终结果查看已结束。').chosen_stem


def validate_calibration_paths(kind,paths,inputs,arc_reference=None):
    """Validate before changing inputs or discarding the current preview."""
    paths=[Path(p) for p in paths]
    if not paths:raise ValueError('没有选择文件。')
    if kind=='arc' and len(paths)!=1:raise ValueError('灯谱每次请选择一个原始二维 FITS。')
    anchor=local_frame(inputs.science[0])
    frames=[local_frame(p) for p in paths]
    expected_lamps = local_frame(arc_reference or inputs.standard_arc).lamps if kind=='arc' else ()
    for frame in frames:
        if frame.shape!=anchor.shape or not detector_matches(frame.detector,anchor.detector):
            raise ValueError(f'{frame.filename} 的图像尺寸、binning、增益或读出速度与本次目标不匹配。')
        if kind!='bias' and frame.config!=inputs.config:
            raise ValueError(f'{frame.filename} 的狭缝、棱栅或滤镜与本次目标不匹配。')
        if frame.kind!=kind:
            raise ValueError(f'{frame.filename} 不是所需的 {kind} 原始定标图像。')
        if kind=='arc' and (not expected_lamps or frame.lamps!=expected_lamps):
            raise ValueError(f'{frame.filename} 灯元素 {frame.lamps} 与当前灯谱 {expected_lamps} 不一致或无法识别。')
        if not (BIASSEC_OVERRIDE or image_header(frame.path)[0].get('BIASSEC')):
            raise ValueError(f'{frame.filename} 缺少 BIASSEC。')
    if kind=='bias':
        frames=select_bias_frames(frames)
        paths=[f.path for f in frames]
    dates={observing_day(f) for f in frames}
    if len(dates)!=1:raise ValueError('一组替换定标请使用同一观测日期的文件。')
    date=next(iter(dates))
    if kind=='arc' and inputs.standard_lamp_day and date!=inputs.standard_lamp_day:
        raise ValueError(f'跨夜标准星需要 {inputs.standard_lamp_day} 当晚的灯谱。')
    return dict(paths=paths,date=date,method='MANUAL_RAW')


CALIBRATION_NAMES={'bias':'Bias','flat':'Flat','arc':'灯谱'}


def current_calibration(kind,inputs,arc_reference=None):
    if kind=='arc':
        path=Path(arc_reference or inputs.standard_arc)
        return dict(paths=[path],date=observing_day(local_frame(path)))
    return dict(paths=list(getattr(inputs,kind)),date=getattr(inputs,kind+'_date'),
                method=getattr(inputs,kind+'_method','LAST10_DATE' if kind=='bias' else 'RAW_COMBINE'))


def record_calibration_change(inputs,kind,replacement,arc_reference=None):
    # Rebuild history on replay as well as after a live selection.
    current=current_calibration(kind,inputs,arc_reference)
    inputs.calibration_defaults.setdefault(kind,current)
    excluded=inputs.rejected_dates.setdefault(kind,set())
    if replacement.get('restore'):
        excluded.clear()
    elif current['date']!=replacement['date']:
        excluded.add(current['date'])


def install_calibration(inputs,kind,replacement):
    record_calibration_change(inputs,kind,replacement)
    setattr(inputs,kind,list(replacement['paths']))
    setattr(inputs,kind+'_date',replacement['date'])
    setattr(inputs,kind+'_method',replacement.get('method','MANUAL_RAW'))


def calibration_from_date(kind,day,inputs,client=None,arc_reference=None,*,search=False,radius=STANDARD_SEARCH_DAYS):
    if not 0<=radius<=365:raise ValueError('搜索范围需为 0–365 天。')
    client=client or Archive()
    anchor=local_frame(inputs.science[0])
    name=CALIBRATION_NAMES[kind]
    current=current_calibration(kind,inputs,arc_reference)
    excluded=inputs.rejected_dates.get(kind,set()) | {current['date']}
    fixed_day=inputs.standard_lamp_day if kind=='arc' else None
    if fixed_day and not search and day!=fixed_day:
        raise ValueError(f'跨夜标准星需要 {fixed_day} 当晚的灯谱。')
    if kind=='arc':
        lamp=local_frame(current['paths'][0])
        if not lamp.lamps:raise ValueError('当前灯谱 FITS 头缺少可识别的灯元素，无法匹配。')
    dates=nearby_dates(day,radius) if search and not fixed_day else (fixed_day or day,)
    last_error=None
    for date in dates:
        if search and not fixed_day and date in excluded:continue
        client.status(f'搜索 {name} · {date}')
        candidates=[f for f in client.page(date) if f.kind==kind and observing_day(f)==date
                    and detector_matches(f.detector,anchor.detector) and (kind=='bias' or f.config==inputs.config)]
        if kind=='bias':
            candidates=select_bias_frames([f for f in candidates if f.object.strip().lower()=='bias_spec'])
        elif kind=='flat':
            candidates=select_flat_frames(candidates,inputs.config)
        else:
            candidates=[f for f in candidates if f.lamps==lamp.lamps and
                        not (search and correction_key(f.filename)==correction_key(lamp.filename))]
            candidates.sort(key=lambda f:(abs((f.mid-anchor.mid).total_seconds()),f.filename))
            if not search and len(candidates)>1:
                index=choose_metadata(f'选择 {date} 的灯谱',
                    [f'{f.filename} | {f.object} | {f.start.isoformat()} | {f.exptime:g}s' for f in candidates])
                candidates=[candidates[index]]
        if not candidates:continue
        groups=([f] for f in candidates) if kind=='arc' else (candidates,)
        for group in groups:
            try:
                paths=[client.download(f,inputs.cache_dir or RAW_CACHE_DIR).path for f in group]
                result=validate_calibration_paths(kind,paths,inputs,arc_reference)
                if result['date']!=date:raise ValueError('下载文件的观测夜与所选日期不同。')
            except ValueError as exc:
                if not search:raise
                last_error=exc
                continue
            result['method']='LAST10_DATE' if kind=='bias' else 'DATE_RAW'
            return result
    period=f'{day} 前后 {radius} 天' if search and not fixed_day else (fixed_day or day)
    reason=f' 最近一次校验失败原因为 {last_error}' if last_error else ''
    raise ValueError(f'{period} 没有找到可更换的 {name}。'+reason)


def standard_from_date(day,inputs,client=None,*,search=False,radius=STANDARD_SEARCH_DAYS):
    """List all positive exposures on one night, optionally finding that night first."""
    datetime.strptime(day,'%Y%m%d')
    if not 0<=radius<=365:raise ValueError('搜索范围需为 0–365 天。')
    client=client or Archive()
    anchor=local_frame(inputs.science[0])
    science_arc=local_frame(inputs.science_arcs[str(inputs.science[0])])
    wanted={standard_key(name) for name in catalog_standard_names(STANDARD_CATALOG_DIR)}
    if search:
        wanted.difference_update(inputs.excluded_standards)
        wanted.discard(standard_key(inputs.standard_name))
    targets={target_key(name) for name in parse_target_names(inputs.target_name)}
    for date in standard_search_dates(day,radius) if search else (day,):
        client.status(f'寻找可更换的标准星文件：{date}')
        frames=client.page(date)
        stars=standard_candidates(frames,inputs.config,anchor,wanted,targets,min_exptime=0.)
        if not stars:continue
        if search and observing_day(stars[0])!=observing_day(anchor):
            try:standard_night_arc(frames,stars[0],science_arc)
            except ValueError:continue
        day=date;break
    else:
        period=f'{day} 前后 {radius} 天' if search else day
        raise StandardNotFound(f'{period} 未找到与本次目标狭缝、棱栅和读出模式一致的可用标准星及配套灯谱，请尝试其他日期。')
    stars.sort(key=lambda f:(abs((f.mid-anchor.mid).total_seconds()),f.filename))
    index=0 if len(stars)==1 else choose_metadata(f'选择 {day} 的标准星',
        [standard_label(f,include_date=False) for f in stars])
    star=client.download(stars[index],inputs.cache_dir or RAW_CACHE_DIR)
    if (star.shape!=anchor.shape or star.config!=inputs.config or not detector_matches(star.detector,anchor.detector)
            or star.kind!='object' or not star.exptime>0 or standard_key(star.object) not in wanted
            or target_key(star.object) in targets):
        raise ValueError('下载的标准星 FITS 头、尺寸或观测配置与本次目标不匹配。')
    header,_=image_header(star.path)
    if not (BIASSEC_OVERRIDE or header.get('BIASSEC')):raise ValueError('标准星 FITS 头缺少 BIASSEC。')
    table=reference_table(star.object,STANDARD_CATALOG_DIR,choose_metadata,choose_reference_file)
    arc=science_arc
    if observing_day(star)!=observing_day(anchor):
        arc=client.download(standard_night_arc(frames if observing_day(star)==day else client.page(observing_day(star)),star,science_arc),inputs.cache_dir or RAW_CACHE_DIR)
        if arc.shape!=star.shape or arc.config!=star.config or not detector_matches(arc.detector,star.detector) or arc.kind!='arc' or observing_day(arc)!=observing_day(star) or (science_arc.lamps and arc.lamps!=science_arc.lamps):
            raise ValueError('下载的标准星灯谱配置、日期或尺寸不匹配。')
    return dict(path=star.path,name=star.object,table=table,date=observing_day(star),arc=arc.path)


class ReplacementDialog(QtWidgets.QDialog):
    def __init__(self,name,details,date,hint_text,can_restore,can_search=True):
        super().__init__(_WORKFLOW_HOST)
        self.setWindowTitle('更换'+name);self.mode='date'
        layout=QtWidgets.QVBoxLayout(self);layout.setContentsMargins(20,20,20,20);layout.setSpacing(16)
        info=QtWidgets.QLabel('当前'+name+'：'+details);info.setWordWrap(True)
        info.setTextFormat(QtCore.Qt.PlainText);layout.addWidget(info)
        layout.addWidget(QtWidgets.QLabel(f'指定{name}的观测日期 YYYYMMDD'))
        self.date=ObservationDateInput(QtCore.QDate.fromString(date,'yyyyMMdd'));layout.addWidget(self.date)
        hint=QtWidgets.QLabel(hint_text)
        hint.setWordWrap(True);layout.addWidget(hint)
        row=QtWidgets.QHBoxLayout();layout.addLayout(row)
        for text,callback in [('按日期查找',self.by_date),(f'自动搜索其他{name}',self.automatic),
                              ('恢复默认',self.restore),('取消',self.reject)]:
            button=QtWidgets.QPushButton(text);button.setMinimumHeight(42);button.setAutoDefault(False)
            if text=='恢复默认':button.setEnabled(can_restore)
            if callback==self.automatic:button.setEnabled(can_search)
            button.clicked.connect(callback);row.addWidget(button)
        screen=self.screen() or QtWidgets.QApplication.primaryScreen()
        self.resize(min(900,screen.availableGeometry().width()-48) if screen else 900,self.sizeHint().height())

    def by_date(self):
        if not self.date.date().isValid():
            QtWidgets.QMessageBox.warning(self,'日期无效','请输入有效的观测日期 YYYYMMDD。');return
        self.mode='date';self.accept()

    def automatic(self):
        self.mode='auto';self.accept()

    def restore(self):
        self.mode='restore';self.accept()


def run_replacement_task(action,message):
    """Share background execution, progress and cancellation across replacements."""
    if _WORKFLOW_HOST is not None:
        host=_WORKFLOW_HOST
        return host.run_background(lambda:action(Archive(status=host.bridge.update)),message)
    progress=QtWidgets.QProgressDialog(message+'…','取消',0,0)
    progress.setMinimumDuration(0);progress.show()
    def status(text):
        progress.setLabelText(text);QtWidgets.QApplication.processEvents()
        if progress.wasCanceled():raise Cancelled('更换文件已取消。')
    try:return action(Archive(status=status))
    finally:progress.close()


def choose_standard_replacement(inputs):
    try:
        current=local_frame(inputs.standard)
        science_day=observing_day(local_frame(inputs.science[0]))
        radius=_WORKFLOW_HOST.args.search_days if _WORKFLOW_HOST is not None else STANDARD_SEARCH_DAYS
        dialog=ReplacementDialog('标准星',standard_label(current),observing_day(current),
            f'以科学目标观测夜 {science_day} 为起点，在前后 {radius} 天内查找，优先往前找。找到后列出同配置标准星，包含短曝光。',
            inputs.default_standard is not None and bool(inputs.excluded_standards))
        if dialog.exec_()!=QtWidgets.QDialog.Accepted:return None
        if dialog.mode=='restore':
            return dict(inputs.default_standard,restore=True)
        automatic=dialog.mode=='auto'
        day=science_day if automatic else dialog.date.date().toString('yyyyMMdd')
        return run_replacement_task(lambda client:standard_from_date(day,inputs,client,search=automatic,radius=radius),
            f'自动搜索 {day} 前后 {radius} 天的标准星' if automatic else f'寻找并下载 {day} 的标准星')
    except Cancelled:return None
    except Exception as exc:
        QtWidgets.QMessageBox.warning(None,'保留当前标准星',str(exc));return None


def choose_calibration_replacement(kind,inputs,mode,arc_reference=None):
    title={'bias':'bias / Zero','flat':'flat / perFlat','arc':'HeNe 灯谱'}[kind]
    try:
        if mode=='local':
            path,_=QtWidgets.QFileDialog.getOpenFileName(None,'选择原始 HeNe 灯谱',
                    str(inputs.cache_dir or RAW_CACHE_DIR),'FITS (*.fits *.fits.fz *.fit *.fit.fz *.fts *.fts.fz)')
            return validate_calibration_paths('arc',[path],inputs,arc_reference) if path else None
        radius=_WORKFLOW_HOST.args.search_days if _WORKFLOW_HOST is not None else STANDARD_SEARCH_DAYS
        science_day=observing_day(local_frame(inputs.science[0]))
        current=current_calibration(kind,inputs,arc_reference)
        default=inputs.calibration_defaults.get(kind,current)
        date=current['date']
        details=Path(current['paths'][0]).name if kind=='arc' else f"{len(current['paths'])} 张"
        fixed_day=inputs.standard_lamp_day if kind=='arc' else None
        hint=(f'跨夜标准星使用 {fixed_day} 同晚的灯谱，自动搜索会跳过当前文件。' if fixed_day else
              f'以科学目标观测夜 {science_day} 为中心，前后 {radius} 天按距离交替搜索，跳过当前和已更换的日期。')
        dialog=ReplacementDialog(CALIBRATION_NAMES[kind],f'{date} · {details}',date,hint,
            current['paths']!=default['paths'] or bool(inputs.rejected_dates.get(kind)),
            radius>0 or bool(fixed_day) or date!=science_day)
        if dialog.exec_()!=QtWidgets.QDialog.Accepted:return None
        if dialog.mode=='restore':return dict(default,restore=True)
        automatic=dialog.mode=='auto'
        day=science_day if automatic else dialog.date.date().toString('yyyyMMdd')
        return run_replacement_task(lambda client:calibration_from_date(kind,day,inputs,client,arc_reference,
                                    search=automatic,radius=radius),
                                    f'自动搜索其他{title}' if automatic else f'寻找并下载 {day} 的 {title}')
    except Cancelled:return None
    except Exception as exc:
        QtWidgets.QMessageBox.warning(None,'保留当前定标',str(exc));return None


class WavelengthWindow(PlotWindow):
    def __init__(self,spectrum,solution,error,title,inputs,arc_reference=None):
        super().__init__(f'Wavelength: {title}')
        if title.startswith('Standard:'):self.set_standard_details(standard_label(local_frame(inputs.standard)))
        self.spectrum=None if spectrum is None else np.asarray(spectrum)
        self.inputs=inputs;self.arc_reference=arc_reference;self.original=solution
        self.solution=solution;self.error=error;self.replacement=None;self.dirty=False
        self.atlas=load_arc_atlas(ARC_LINE_FILE)
        self.line_pix=np.array([]);self.line_wave=np.array([]);self.active=np.array([],dtype=bool)
        self.axes=self.figure.subplots(2,1)
        controls=QtWidgets.QHBoxLayout()
        self.edit_mode=QtWidgets.QComboBox();self.edit_mode.addItems(['浏览','标认 / 修改灯线','删除灯线','恢复灯线'])
        self.degree=QtWidgets.QSpinBox();self.degree.setRange(2,5)
        self.degree.setValue(solution['degree'] if solution is not None else WAVE_FIT_DEGREE)
        controls.addWidget(QtWidgets.QLabel('鼠标模式'));controls.addWidget(self.edit_mode)
        controls.addWidget(QtWidgets.QLabel('多项式阶数'));controls.addWidget(self.degree)
        controls.addStretch(1);self.layout.insertLayout(1,controls)
        self.buttons([('重新拟合 (F)',self.refit),('恢复自动结果',self.restore)])
        self.buttons([('更换灯谱日期',lambda:self.replace('date')),('使用本地灯谱',lambda:self.replace('local'))])
        self.set_primary(self.confirm)
        self.degree.valueChanged.connect(self.mark_dirty)
        self.canvas.setFocusPolicy(QtCore.Qt.StrongFocus)
        self.canvas.mpl_connect('button_press_event',self.clicked)
        self.canvas.mpl_connect('key_press_event',self.key)
        self.reset_lines();self.draw()

    def reset_lines(self):
        if self.solution is not None:
            rejected_pix = self.solution.get('rejected_pix', [])
            rejected_wave = self.solution.get('rejected_wave', [])
            pixels = np.r_[self.solution['matched_pix'], rejected_pix]
            waves = np.r_[self.solution['matched_wave'], rejected_wave]
            active = np.arange(len(pixels)) < len(self.solution['matched_pix'])
            order = np.argsort(pixels)
            self.line_pix, self.line_wave, self.active = pixels[order], waves[order], active[order]
        else:
            self.line_pix = self.line_wave = np.array([])
            self.active = np.array([], dtype=bool)
        self.auto_rejected = ~self.active

    def mark_dirty(self,*_):
        self.dirty=True;self.adopt.setEnabled(False);self.draw(preserve_view=True)

    def pixel_at_event(self,event):
        if event.inaxes is not self.axes[0] or event.xdata is None or self.toolbar.mode or self.spectrum is None:return None
        if self.solution is None:return float(event.xdata)
        pixels=np.arange(len(self.spectrum),dtype=float)
        return float(np.interp(event.xdata,wavelength_at(self.solution,pixels),pixels))

    def set_line(self,pixel,wave):
        if not (0<=pixel<len(self.spectrum)) or not np.isfinite(wave):raise ValueError('灯线位置或波长无效。')
        if len(self.line_pix) and np.min(np.abs(self.line_pix-pixel))<3:
            index=int(np.argmin(np.abs(self.line_pix-pixel)));self.line_pix[index]=pixel
            self.line_wave[index]=wave;self.active[index]=True
            self.auto_rejected[index]=False
        else:
            self.line_pix=np.append(self.line_pix,pixel);self.line_wave=np.append(self.line_wave,wave);self.active=np.append(self.active,True)
            self.auto_rejected=np.append(self.auto_rejected,False)
        self.mark_dirty()

    def edit(self,event,mode):
        if mode in ('delete','restore'):
            if not len(self.line_pix):return
            if event.inaxes is self.axes[1]:
                if self.solution is None or self.toolbar.mode:return
                residual=self.line_wave-wavelength_at(self.solution,self.line_pix)
                points=self.axes[1].transData.transform(np.column_stack((self.line_wave,residual)))
                distance=np.hypot(points[:,0]-event.x,points[:,1]-event.y);limit=22
            else:
                pixel=self.pixel_at_event(event)
                if pixel is None:return
                distance=abs(self.line_pix-pixel);limit=8
            eligible = ~self.active if mode=='restore' else self.active | self.auto_rejected
            distance[~eligible] = np.inf
            index=int(np.argmin(distance))
            if distance[index]>limit:return
            self.active[index]=mode=='restore';self.auto_rejected[index]=False;self.mark_dirty();return
        pixel=self.pixel_at_event(event)
        if pixel is None:return
        if mode!='identify':return
        peaks=np.asarray(self.solution.get('peaks',[])) if self.solution is not None else np.array([])
        if peaks.size and np.min(np.abs(peaks-pixel))<=8:pixel=float(peaks[np.argmin(np.abs(peaks-pixel))])
        else:
            lo=max(0,int(round(pixel))-4);hi=min(len(self.spectrum),int(round(pixel))+5)
            maximum=lo+int(np.argmax(self.spectrum[lo:hi]))
            measurement = arc_flank_center(self.spectrum, maximum, require_flat=True)
            pixel = (measurement[0] if measurement is not None
                     else float(refine_peak_centers(self.spectrum,np.array([maximum]))[0]))
        predicted=float(wavelength_at(self.solution,pixel)) if self.solution is not None else 4471.479
        nearest=float(self.atlas[np.argmin(np.abs(self.atlas-predicted))])
        value,ok=QtWidgets.QInputDialog.getDouble(self,'标认灯线',f'像素 {pixel:.3f}；请输入参考空气波长 / Å：',nearest,3000.,11000.,4)
        if ok:self.set_line(pixel,value)

    def clicked(self,event):
        if event.button==1:self.edit(event,['browse','identify','delete','restore'][self.edit_mode.currentIndex()])

    def key(self,event):
        if event.key in ('d','u'):self.edit(event,'delete' if event.key=='d' else 'restore')
        elif event.key=='f':self.refit()

    def refit(self):
        if self.spectrum is None:return
        eligible = self.active | self.auto_rejected
        try:
            extras={key:self.solution[key] for key in ('peaks','prominences','arc_smooth') if self.solution is not None and key in self.solution}
            candidate=fit_identified_arc(self.line_pix[eligible],self.line_wave[eligible],self.degree.value(),len(self.spectrum),extras)
        except ValueError as exc:
            self.dirty=True;self.adopt.setEnabled(False);self.status.setText(str(exc));return
        preserve=self.solution is not None
        self.auto_rejected = eligible & np.isin(self.line_pix,candidate['rejected_pix'])
        self.active = eligible & ~self.auto_rejected
        self.solution=candidate;self.error=None;self.dirty=False;self.draw(preserve_view=preserve)

    def restore(self):
        self.solution=self.original;self.reset_lines();self.dirty=False
        self.degree.blockSignals(True);self.degree.setValue(self.original['degree'] if self.original is not None else WAVE_FIT_DEGREE);self.degree.blockSignals(False)
        self.draw()

    def replace(self,mode):
        result=choose_calibration_replacement('arc',self.inputs,mode,self.arc_reference)
        if result is not None:self.replacement=result;self.accept()

    def confirm(self):
        if self.solution is not None and not self.dirty:
            self.replacement={'solution':self.solution};self.accept()

    def draw(self,preserve_view=False):
        limits=[(ax.get_xlim(),ax.get_ylim()) for ax in self.axes] if preserve_view else None
        top,bottom=self.axes
        for ax in self.axes:ax.clear();ax.grid(alpha=.15)
        solution=self.solution
        if self.spectrum is not None:
            pixels=np.arange(len(self.spectrum),dtype=float)
            coords=wavelength_at(solution,pixels) if solution is not None else pixels
            top.plot(coords,self.spectrum,color='0.2',lw=.8)
            finite=self.spectrum[np.isfinite(self.spectrum)]
            if finite.size and finite.max()>0:top.set_ylim(min(0.,float(finite.min())),float(finite.max())*1.7)
            top.set(xlabel='Wavelength (Angstrom, air)' if solution is not None else 'Dispersion pixel',ylabel='Lamp counts')
            positions=wavelength_at(solution,self.line_pix) if solution is not None else self.line_pix
            for index,(pixel,reference,active) in enumerate(zip(self.line_pix,self.line_wave,self.active)):
                pos=positions[index];height=float(np.interp(pixel,pixels,self.spectrum))
                if active:
                    top.axvline(pos,color='tab:blue',alpha=.35,lw=.7)
                    top.annotate(f'{reference:.3f}',(pos,height),xytext=(2,10+12*(index%2)),textcoords='offset points',rotation=90,fontsize=7,clip_on=True)
                elif self.auto_rejected[index]:
                    top.axvline(pos,color='tab:red',ls='--',alpha=.55,lw=.8)
                    top.plot(pos,height,'x',color='tab:red',ms=7)
                    top.annotate(f'{reference:.3f}',(pos,height),xytext=(2,10+12*(index%2)),
                                 textcoords='offset points',rotation=90,fontsize=7,color='tab:red',clip_on=True)
                else:
                    top.plot(pos,height,'x',color='0.5')
            if solution is not None:
                residual=self.line_wave-wavelength_at(solution,self.line_pix)
                bottom.plot(self.line_wave[self.active],residual[self.active],'+',color='tab:blue')
                bottom.plot(self.line_wave[self.auto_rejected],residual[self.auto_rejected],'x',color='tab:red')
                manual_deleted = ~self.active & ~self.auto_rejected
                bottom.plot(self.line_wave[manual_deleted],residual[manual_deleted],'x',color='0.5')
                bottom.axhline(0,color='0.5',lw=.7)
                for limit in (-ARC_LINE_RESIDUAL_LIMIT,ARC_LINE_RESIDUAL_LIMIT):
                    bottom.axhline(limit,color='0.65',ls=':',lw=.7)
                lower=float(solution['matched_wave'].min());upper=float(solution['matched_wave'].max())
                top.axvspan(coords.min(),lower,color='tab:orange',alpha=.12)
                top.axvspan(upper,coords.max(),color='tab:orange',alpha=.12)
                top.set_title(f"HeNe: {solution['nmatch']} lines, degree={solution['degree']}, RMS={solution['rms']:.3f} Angstrom")
                message=(f"采用 {solution['nmatch']} 条，{solution['degree']} 阶，RMS={solution['rms']:.3f} Å。"
                         f"灯线约束 {lower:.1f}–{upper:.1f} Å，橙色为外推区。")
            else:message='自动定标失败：'+str(self.error)+'。可手动标认，或更换灯谱。'
        else:message='灯谱读取失败：'+str(self.error)+'。请选择其他日期或本地文件。'
        bottom.set(xlabel='Reference wavelength (Angstrom, air)',ylabel='Reference - fit (Angstrom)')
        if self.dirty:message='灯线或阶数已更改，请重新拟合后再采用。'
        self.status.setText(message+f'\n红色 × 为自动剔除（{self.auto_rejected.sum()} 条，阈值 1 Å）。'
                            'D 删除，U 恢复，F 重拟合。')
        self.adopt.setEnabled(solution is not None and not self.dirty)
        if limits:
            for ax,(xlim,ylim) in zip(self.axes,limits):
                if ax is bottom and not self.dirty:
                    auto_ylim = ax.get_ylim()
                    ylim = min(ylim[0],auto_ylim[0]),max(ylim[1],auto_ylim[1])
                ax.set_xlim(xlim);ax.set_ylim(ylim)
        self.canvas.draw_idle()


def rectification_summary(cal):
    ny,nx=cal['input_shape'];c=cal['corners']
    return (f"RMS={cal['total_rms']:.3f} Å\n"
            f"校正前图像角点波长（Å，边缘可能为外推）：\n"
            f"(1, 1) = {c[0]:.3f}    ({nx}, 1) = {c[1]:.3f}\n"
            f"(1, {ny}) = {c[2]:.3f}    ({nx}, {ny}) = {c[3]:.3f}")


class RectificationWindow(PlotWindow):
    def __init__(self,arc,calibration,error,title,inputs,path):
        super().__init__('二维波长校正：'+title)
        if title.startswith('Standard:'):self.set_standard_details(standard_label(local_frame(inputs.standard)))
        fonts={f.name for f in font_manager.fontManager.ttflist}
        self.plot_font=next((name for name in ['Noto Sans CJK SC','Microsoft YaHei','Heiti SC','WenQuanYi Zen Hei','Arial Unicode MS'] if name in fonts),'DejaVu Sans')
        self.status.setFixedHeight(4*self.status.fontMetrics().lineSpacing()+12)
        self.inputs=inputs;self.path=path;self.decision=None;self.calibration=calibration;self.arc=arc
        self.rectified=None if calibration is None else rectify_image(arc,calibration)
        controls=QtWidgets.QHBoxLayout()
        self.xorder=QtWidgets.QSpinBox();self.yorder=QtWidgets.QSpinBox()
        for label,widget,key,default in [('X order',self.xorder,'xorder',3),('Y order',self.yorder,'yorder',3)]:
            controls.addWidget(QtWidgets.QLabel(label));widget.setRange(1 if key=='xorder' else 2,6);widget.setValue(default if calibration is None else calibration[key])
            widget.setToolTip('与IRAF相同：order为项数，例如6对应最高5次幂。');controls.addWidget(widget)
        self.view_mode=QtWidgets.QComboBox();self.view_mode.addItems(['局部放大','全图'])
        controls.addWidget(self.view_mode)
        self.line=QtWidgets.QComboBox()
        if calibration is not None:
            waves=calibration['identify_solution']['matched_wave']
            for value in waves:self.line.addItem(f'{value:.3f} Å',float(value))
            pixels=np.asarray(calibration['identify_solution']['matched_pix'])
            self.line.setCurrentIndex(int(np.argmin(abs(pixels-.575*(arc.shape[0]-1)))))
        controls.addWidget(QtWidgets.QLabel('对比灯线'));controls.addWidget(self.line)
        self.spatial=QtWidgets.QDoubleSpinBox();self.spatial.setRange(1,arc.shape[1]);self.spatial.setDecimals(0)
        self.spatial.setValue(arc.shape[1]//2+1);controls.addWidget(QtWidgets.QLabel('定位 X'));controls.addWidget(self.spatial)
        controls.addStretch();self.layout.insertLayout(1,controls)
        self.readout=QtWidgets.QLabel('移动鼠标或点击下方残差点：显示裁切后图像 x、y（从1起）、参考波长及残差。')
        self.layout.insertWidget(2,self.readout)
        grid=self.figure.subplots(2,2,gridspec_kw=dict(height_ratios=[1.4,1]));self.images=list(grid[0]);self.residual_axes=list(grid[1])
        self.selected_point=None;self.selected_artists=[]
        for ax,coord,label in zip(self.residual_axes,['x','y'],['X（图像列，像素）','Y（图像行，像素）']):
            if calibration is not None:
                ax.plot(calibration['sample_'+coord],calibration['sample_residual'],'+',ms=4,label='拟合点')
                ax.plot(calibration['check_'+coord],calibration['check_residual'],'.',ms=3,alpha=.6,label='独立检验点')
                ax.plot(calibration['rejected_'+coord],calibration['rejected_residual'],'x',color='.65',ms=3,label='已剔除点')
                ax.axhline(0,color='.5',lw=.7);ax.legend(fontsize=8)
            ax.set(xlabel=label,ylabel='拟合 − 参考波长（Å）');ax.grid(alpha=.2)
        if calibration is None:
            self.status.setText('二维定标未通过：'+str(error)+'；请更换灯谱或重新拟合。');self.adopt.setEnabled(False)
        else:self.status.setText(rectification_summary(calibration))
        self.buttons([('重新拟合',self.refit),('更换灯谱日期',lambda:self.replace_arc('date')),
                      ('使用本地灯谱',lambda:self.replace_arc('local'))])
        self.current_orders=None if calibration is None else (calibration['xorder'],calibration['yorder'])
        self.current_status=self.status.text()
        for widget in [self.xorder,self.yorder]:widget.valueChanged.connect(self.parameters_changed)
        for widget in [self.view_mode,self.line]:widget.currentIndexChanged.connect(self.draw_comparison)
        self.spatial.valueChanged.connect(self.draw_comparison)
        self.canvas.mpl_connect('motion_notify_event',self.show_coordinates)
        self.canvas.mpl_connect('button_press_event',self.select_coordinate)
        self.draw_comparison()
    def parameters_changed(self):
        changed=(self.xorder.value(),self.yorder.value())!=self.current_orders
        self.adopt.setEnabled(not changed and self.calibration is not None)
        self.status.setText('X/Y order已更改，请点击重新拟合。' if changed else self.current_status)
    def refit(self):self.decision={'xorder':self.xorder.value(),'yorder':self.yorder.value()};self.accept()
    def replace_arc(self,mode):
        value=choose_calibration_replacement('arc',self.inputs,mode,self.path)
        if value is not None:self.decision=value;self.accept()
    def draw_comparison(self,*_):
        cal=self.calibration;ny,nx=self.arc.shape
        raw_y=np.arange(ny)+1
        rect_y=raw_y if cal is None else cal['centers']+1
        wavelength=self.line.currentData()
        reference_y=ny/2 if cal is None or wavelength is None else float(np.interp(wavelength,np.polyval(cal['solution']['coef'],cal['centers']),cal['centers']))
        center=self.spatial.value()-1
        native_y=reference_y if cal is None else float(cal['tilt'].c2d(reference_y,center))
        for index,(ax,data,y) in enumerate(zip(self.images,[self.arc,self.rectified],[raw_y,rect_y])):
            ax.clear()
            if data is None:ax.set_title('等待有效二维波长解');continue
            if self.view_mode.currentIndex()==0:
                yc=native_y if index==0 else reference_y
                height=min(750.,float(y[-1]-y[0]+1))
                low_y=float(np.clip(yc+1-height/2,y[0]-.5,y[-1]+.5-height))
                region=(y>=low_y)&(y<=low_y+height)
                low,high=safe_percentiles(data[region],(5,99.5))
                ax.set_xlim(.5,nx+.5);ax.set_ylim(low_y,low_y+height)
            else:
                low,high=safe_percentiles(data,(5,99.8));ax.set_xlim(.5,nx+.5);ax.set_ylim(y[0]-.5,y[-1]+.5)
            ax.imshow(data,origin='lower',cmap='gray',aspect='equal',vmin=low,vmax=high,extent=(.5,nx+.5,y[0]-.5,y[-1]+.5))
            ax.set(title='校正前' if index==0 else '校正后',xlabel='X（列，像素）',ylabel='Y（原图行）' if index==0 else 'Y（参考位置行）')
            if cal is not None and wavelength is not None:
                xx=np.linspace(0,nx-1,300);yy=cal['tilt'].c2d(np.full_like(xx,reference_y),xx) if index==0 else np.full_like(xx,reference_y)
                ax.plot(xx+1,yy+1,color='tab:red',lw=.7,alpha=.65)
        for ax in self.images+self.residual_axes:
            labels=[ax.title,ax.xaxis.label,ax.yaxis.label]
            if ax.get_legend() is not None:labels+=list(ax.get_legend().get_texts())
            for label in labels:label.set_fontfamily(self.plot_font)
        self.canvas.draw_idle()
    def nearest_point(self,event):
        cal=self.calibration
        if cal is None or event.inaxes not in self.residual_axes:return None
        coord='x' if event.inaxes is self.residual_axes[0] else 'y'
        best=None
        for kind in ['sample','check','rejected']:
            xy=np.column_stack((cal[kind+'_'+coord],cal[kind+'_residual']))
            if not len(xy):continue
            screen=event.inaxes.transData.transform(xy);distance=np.linalg.norm(screen-np.array([event.x,event.y]),axis=1)
            i=int(np.argmin(distance))
            if distance[i]<16 and (best is None or distance[i]<best[0]):best=(float(distance[i]),kind,i)
        return None if best is None else best[1:]
    def show_coordinates(self,event):
        cal=self.calibration
        if cal is None:return
        point=self.nearest_point(event)
        if point is not None:
            self.point_readout(point)
        elif event.inaxes in self.images and event.xdata is not None and event.ydata is not None:
            x,y=event.xdata,event.ydata
            wave=cal['tilt'].wavelength(y-1,x-1) if event.inaxes is self.images[0] else np.polyval(cal['solution']['coef'],y-1)
            self.readout.setText(f'x={x:.2f}，y={y:.2f}；拟合波长={wave:.3f} Å。下方点可查看实测残差。')
    def point_readout(self,point):
        cal=self.calibration;kind,i=point
        x=cal[kind+'_x'][i];y=cal[kind+'_y'][i];wave=cal[kind+'_wave'][i];res=cal[kind+'_residual'][i]
        label={'sample':'拟合点','check':'独立检验点','rejected':'已剔除点'}[kind]
        self.readout.setText(f'x={x:.2f}，y={y:.2f}；参考波长={wave:.3f} Å；拟合波长={wave+res:.3f} Å；残差={res:+.3f} Å（{label}）')
    def select_coordinate(self,event):
        if event.button!=1 or self.toolbar.mode:return
        point=self.nearest_point(event)
        if point is None:return
        self.selected_point=point;kind,i=point;cal=self.calibration
        self.spatial.setValue(cal[kind+'_x'][i])
        waves=cal['identify_solution']['matched_wave'];self.line.setCurrentIndex(int(np.argmin(abs(waves-cal[kind+'_wave'][i]))))
        for artist in self.selected_artists:artist.remove()
        self.selected_artists=[]
        for ax,coord in zip(self.residual_axes,['x','y']):
            self.selected_artists.extend(ax.plot(cal[kind+'_'+coord][i],cal[kind+'_residual'][i],'o',mfc='none',mec='red',ms=8))
        self.point_readout(point);self.canvas.draw_idle()


def show_rectification(arc,calibration,error,title,inputs,path):
    return accepted_dialog(RectificationWindow(arc,calibration,error,title,inputs,path),'二维定标检查已取消。').decision


def show_wavelength(spectrum,solution,error,title,inputs,arc_reference=None):
    return accepted_dialog(WavelengthWindow(spectrum,solution,error,title,inputs,arc_reference),'波长定标检查已取消。').replacement


def choose_metadata(title,options):
    if _WORKFLOW_HOST is not None and QtCore.QThread.currentThread()!=QtWidgets.QApplication.instance().thread():
        return _WORKFLOW_HOST.bridge.call(choose_metadata,title,options)
    if tuple(options)==EXPOSURE_COMBINE_OPTIONS:
        dialog=QtWidgets.QMessageBox(_WORKFLOW_HOST)
        dialog.setWindowTitle('科学曝光叠加');dialog.setText(title)
        dialog.setInformativeText('叠加时逐张抽谱与定标，再对齐波长合成一组最终结果。')
        yes=dialog.addButton(options[0],QtWidgets.QMessageBox.AcceptRole)
        single=dialog.addButton(options[1],QtWidgets.QMessageBox.ActionRole)
        cancel=dialog.addButton('取消',QtWidgets.QMessageBox.RejectRole)
        dialog.setDefaultButton(yes);dialog.setEscapeButton(cancel)
        for button in (yes,single,cancel):button.setMinimumHeight(44)
        dialog.exec_()
        if dialog.clickedButton() is yes:return 0
        if dialog.clickedButton() is single:return 1
        raise Cancelled('曝光叠加选择已取消。')
    dialog=QtWidgets.QInputDialog(_WORKFLOW_HOST);dialog.setWindowTitle(title)
    dialog.setLabelText('请选择标准星（名称 | 狭缝棱栅 | 曝光时长）：' if '标准星' in title else '请选择实际使用的配置/文件：')
    dialog.setComboBoxItems(options);dialog.setComboBoxEditable(False)
    combo=dialog.findChild(QtWidgets.QComboBox)
    combo.setSizeAdjustPolicy(QtWidgets.QComboBox.AdjustToMinimumContentsLengthWithIcon)
    for index,option in enumerate(options):combo.setItemData(index,option,QtCore.Qt.ToolTipRole)
    screen=dialog.screen() or QtWidgets.QApplication.primaryScreen()
    available=screen.availableGeometry().width() if screen is not None else 1440
    width=min(max(1,available-48),max(900,max((combo.fontMetrics().horizontalAdvance(s) for s in options),default=0)+100))
    dialog.setMinimumWidth(width);dialog.resize(width,dialog.sizeHint().height())
    if dialog.exec_()!=QtWidgets.QDialog.Accepted:raise Cancelled('数据选择已取消。')
    return combo.currentIndex()


def choose_reference_file(title,directory):
    if _WORKFLOW_HOST is not None and QtCore.QThread.currentThread()!=QtWidgets.QApplication.instance().thread():
        return _WORKFLOW_HOST.bridge.call(choose_reference_file,title,directory)
    selected,_=QtWidgets.QFileDialog.getOpenFileName(None,title,str(directory),'IRAF standard tables (*.dat)')
    if not selected:raise Cancelled('标准星表选择已取消。')
    return Path(selected)


def resolve_missing_standard(day,radius):
    if _WORKFLOW_HOST is not None and QtCore.QThread.currentThread()!=QtWidgets.QApplication.instance().thread():
        return _WORKFLOW_HOST.bridge.call(resolve_missing_standard,day,radius)
    box=QtWidgets.QMessageBox()
    box.setWindowTitle('未找到标准星')
    box.setText(f'观测日期前后{radius}天未找到曝光时长大于 {STANDARD_EXPTIME_MIN:g} s 的匹配标准星，是否扩大搜索范围或者手动上传标准星文件？')
    expand=box.addButton('扩大搜索范围',QtWidgets.QMessageBox.ActionRole)
    expand.setEnabled(radius<365)
    manual=box.addButton('手动上传标准星文件',QtWidgets.QMessageBox.ActionRole)
    box.addButton('取消',QtWidgets.QMessageBox.RejectRole);box.exec_()
    if box.clickedButton() is expand:
        days,ok=QtWidgets.QInputDialog.getInt(None,'扩大标准星搜索范围','前后搜索天数（优先往前找）：',min(365,radius+10),radius+1,365)
        if ok:return days
        raise Cancelled('标准星搜索已取消。')
    if box.clickedButton() is manual:
        path,_=QtWidgets.QFileDialog.getOpenFileName(None,'选择标准星原始二维 FITS（不会上传到服务器）',str(ROOT),'Raw FITS (*.fits *.fits.fz *.fit *.fit.fz *.fts *.fts.fz)')
        if path:return Path(path)
        raise Cancelled('手动标准星选择已取消。')
    raise Cancelled('标准星搜索已取消。')


def observation_dates(value,target=None):
    tokens=re.split(r'[\s,，;；、]+',str(value or '').strip())
    days={}
    for token in filter(None,tokens):
        day='20'+token if re.fullmatch(r'[0-9]{6}',token) else token
        try:
            if not re.fullmatch(r'[0-9]{8}',day):raise ValueError
            datetime.strptime(day,'%Y%m%d')
        except ValueError:
            raise ValueError(f'无效观测日期 {token}，请按 YYYYMMDD 或 YYMMDD 输入。') from None
        days[day]=None
    if not days:raise ValueError('请输入观测日期。')
    if len(days)>1 and (not target or len(parse_target_names(target))!=1):
        raise ValueError('多个观测日期请只输入一个目标。')
    return list(days)


class ObservationDateInput(QtWidgets.QWidget):
    def __init__(self,date,multiple=False):
        super().__init__();self.multiple=multiple
        row=QtWidgets.QHBoxLayout(self);row.setContentsMargins(0,0,0,0);row.setSpacing(8)
        if multiple:
            self.editor=QtWidgets.QPlainTextEdit()
            self.editor.setFixedHeight(86)
            self.editor.setTabChangesFocus(True)
            self.editor.setPlaceholderText('20251026 20251108 20251204')
            self.editor.setStyleSheet('font-size: 20px; padding: 4px; border: 1px solid #b9c5d3; border-radius: 5px;')
        else:
            self.editor=QtWidgets.QLineEdit();self.editor.setFixedHeight(52)
            self.editor.setValidator(QtGui.QRegularExpressionValidator(QtCore.QRegularExpression('[0-9]{0,8}'),self))
        self.button=QtWidgets.QPushButton('日历');self.button.setAutoDefault(False);self.button.setFixedSize(76,52)
        self.button.setStyleSheet('font-size: 16px; padding: 0 8px;')
        row.addWidget(self.editor,1);row.addWidget(self.button)
        self.popup=QtWidgets.QMenu(self);self.calendar=QtWidgets.QCalendarWidget()
        self.calendar.setVerticalHeaderFormat(QtWidgets.QCalendarWidget.NoVerticalHeader)
        self.calendar.setMinimumSize(330,260);self.calendar.setStyleSheet('font-size: 14px;')
        action=QtWidgets.QWidgetAction(self.popup);action.setDefaultWidget(self.calendar);self.popup.addAction(action)
        self.button.clicked.connect(self.show_calendar);self.calendar.clicked.connect(self.picked)
        self.setDate(date)

    def text(self):
        return (self.editor.toPlainText() if self.multiple else self.editor.text()).strip()
    def date(self):
        token=re.split(r'[\s,，;；、]+',self.text())[0]
        return QtCore.QDate.fromString('20'+token if self.multiple and len(token)==6 else token,'yyyyMMdd')
    def setDate(self,date):
        text=date.toString('yyyyMMdd')
        if self.multiple:self.editor.setPlainText(text);self.editor.selectAll()
        else:self.editor.setText(text)
    def picked(self,date):
        if self.multiple:
            cursor=self.editor.textCursor()
            if not cursor.hasSelection():
                cursor.movePosition(QtGui.QTextCursor.End)
                if self.text():cursor.insertText(' ')
            cursor.insertText(date.toString('yyyyMMdd'))
            self.editor.setTextCursor(cursor)
        else:self.setDate(date)
        self.popup.hide()
    def show_calendar(self):
        date=self.date()
        self.calendar.setSelectedDate(date if date.isValid() else QtCore.QDate.currentDate().addDays(-1))
        self.popup.popup(self.button.mapToGlobal(QtCore.QPoint(0,self.button.height()+4)))


class FileCorrectionDialog(QtWidgets.QDialog):
    """Edit metadata shared by archive selection and every local FITS read."""
    def __init__(self,day,parent=None):
        super().__init__(parent)
        self.setWindowTitle('检查数据目录');self.resize(1050,680)
        self.setStyleSheet(parent.styleSheet() if parent is not None else '')
        self.frames=[]
        layout=QtWidgets.QVBoxLayout(self);layout.setSpacing(12)
        top=QtWidgets.QHBoxLayout()
        self.day=ObservationDateInput(day)
        top.addWidget(QtWidgets.QLabel('观测日期'));top.addWidget(self.day)
        load=QtWidgets.QPushButton('读取当天观测列表');load.clicked.connect(self.load_archive)
        local=QtWidgets.QPushButton('选择本地 FITS');local.clicked.connect(self.load_local)
        top.addWidget(load);top.addWidget(local);layout.addLayout(top)
        self.table=QtWidgets.QTableWidget(0,6)
        self.table.setHorizontalHeaderLabels(['文件名','Object','类型','光路配置','曝光 / s','已修正'])
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.setSelectionMode(QtWidgets.QAbstractItemView.SingleSelection)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeToContents)
        self.table.horizontalHeader().setSectionResizeMode(3,QtWidgets.QHeaderView.Stretch)
        self.table.currentCellChanged.connect(self.select_row);layout.addWidget(self.table,1)
        form=QtWidgets.QFormLayout()
        self.role=QtWidgets.QComboBox()
        for label,kind in [('科学目标','object'),('标准星','object'),('灯谱','arc'),('Bias','bias'),('Flat','flat'),('其他','other')]:
            self.role.addItem(label,kind)
        self.name=QtWidgets.QLineEdit()
        self.config=QtWidgets.QLineEdit()
        self.config.setPlaceholderText('例如 lslit2_51*open*grism3*open*open*mirror_in*lamp_neon_helium')
        form.addRow('文件类型',self.role);form.addRow('名称 / OBJECT',self.name)
        form.addRow('光路 / FILTER',self.config);layout.addLayout(form)
        self.role.currentIndexChanged.connect(self.role_changed)
        self.note=QtWidgets.QLabel('选择一条记录后修改。灯谱名称可填写 HeNe；标准星名称应与 specstand 中的星名一致。\n'
            '修正按文件名保存，自动用于下载筛选和本地处理。原始 FITS 保留，可随时恢复原始信息。')
        self.note.setWordWrap(True);self.note.setTextFormat(QtCore.Qt.PlainText);layout.addWidget(self.note)
        row=QtWidgets.QHBoxLayout();layout.addLayout(row)
        self.restore=QtWidgets.QPushButton('恢复原始信息');self.restore.clicked.connect(self.restore_record)
        self.save=QtWidgets.QPushButton('保存修正');self.save.clicked.connect(self.save_record)
        close=QtWidgets.QPushButton('关闭');close.clicked.connect(self.accept)
        row.addWidget(self.restore);row.addStretch(1);row.addWidget(self.save);row.addWidget(close)
        self.select_row(-1)

    def load_archive(self):
        if not self.day.date().isValid():return
        day=self.day.date().toString('yyyyMMdd')
        try:
            frames=run_replacement_task(lambda client:client.page(day),'读取 '+day+' 的观测列表')
            self.display(frames)
            if not frames:self.note.setText(day+' 没有可读取的观测记录。')
        except Cancelled:pass
        except Exception as exc:QtWidgets.QMessageBox.warning(self,'读取失败',str(exc))

    def load_local(self):
        paths,_=QtWidgets.QFileDialog.getOpenFileNames(self,'选择需要修正的原始 FITS',str(RAW_CACHE_DIR),
            'FITS (*.fits *.fits.fz *.fit *.fit.fz *.fts *.fts.fz)')
        if not paths:return
        try:self.display([local_frame(Path(p)) for p in paths])
        except Exception as exc:QtWidgets.QMessageBox.warning(self,'读取失败',str(exc))

    def frame_path(self,frame):
        return frame.path or frame.filename

    def display(self,frames,selected=0):
        self.frames=frames
        self.table.blockSignals(True);self.table.setRowCount(len(frames))
        corrections=file_corrections()
        for i,frame in enumerate(frames):
            record=corrections.get(correction_key(self.frame_path(frame)),{})
            original=frame.original_metadata
            kind=record.get('LJTROLE',original.get('LJTROLE',frame.kind))
            kind={'object':'目标 / 标准星','arc':'灯谱','bias':'Bias','flat':'Flat','other':'其他'}[kind]
            values=[frame.filename,record.get('OBJECT',original.get('OBJECT',frame.object)),
                kind,record.get('FILTER',self.config_text(frame)),f'{frame.exptime:g}',
                '是' if record else '']
            for j,value in enumerate(values):
                cell=QtWidgets.QTableWidgetItem(value);cell.setToolTip(value)
                self.table.setItem(i,j,cell)
        self.table.blockSignals(False)
        if frames:
            selected=min(selected,len(frames)-1)
            self.table.setCurrentCell(selected,0);self.select_row(selected)
        else:self.select_row(-1)

    def config_text(self,frame):
        if frame.original_metadata:return frame.original_metadata['FILTER']
        if frame.path is not None:
            header,_=image_header(frame.path)
            return str(header.get('FILTER') or '*'.join(str(header.get(f'FILTER{i}','open')) for i in range(1,8)))
        return '*'.join([*(frame.config.optics if frame.config else ()),
            'mirror_in' if frame.kind in {'arc','flat'} else 'mirror_out',
            'lamp_'+'_'.join(frame.lamps) if frame.lamps else 'lamp_halogen' if frame.kind=='flat' else 'lamp_off'])

    def select_row(self,index,*_):
        enabled=0<=index<len(self.frames)
        for widget in (self.role,self.name,self.config,self.save,self.restore):widget.setEnabled(enabled)
        if not enabled:return
        frame=self.frames[index];record=file_corrections().get(correction_key(self.frame_path(frame)),{})
        name=record.get('OBJECT',frame.original_metadata.get('OBJECT',frame.object))
        kind=record.get('LJTROLE',frame.original_metadata.get('LJTROLE',frame.kind))
        self.role.blockSignals(True)
        choice=self.role.findData(kind)
        if kind=='object' and reference_candidates(name,STANDARD_CATALOG_DIR):choice=1
        self.role.setCurrentIndex(max(0,choice));self.role.blockSignals(False)
        self.name.setText(name);self.config.setText(record.get('FILTER',self.config_text(frame)))
        self.restore.setEnabled(bool(record))

    def role_changed(self,*_):
        kind=self.role.currentData()
        if kind not in {'object','arc','bias','flat'}:return
        optics=[t for t in re.split(r'[,\s*]+',self.config.text()) if t and not t.lower().startswith(('mirror_','lamp_'))]
        lamps=tuple(t for t in lamp_elements(self.config.text()) if t in {'helium','neon'})
        mirror='mirror_in' if kind in {'arc','flat'} else 'mirror_out'
        lamp='lamp_'+'_'.join(lamps or ('neon','helium')) if kind=='arc' else 'lamp_halogen' if kind=='flat' else 'lamp_off'
        self.config.setText('*'.join([*optics,mirror,lamp]))
        if kind=='bias':self.name.setText('bias_spec')
        elif kind=='flat':self.name.setText('flat')
        elif kind=='arc':self.name.setText('HeNe')

    def save_record(self):
        index=self.table.currentRow()
        if index<0:return
        try:
            save_file_correction(self.frame_path(self.frames[index]),
                dict(OBJECT=self.name.text().strip(),FILTER=self.config.text().strip(),LJTROLE=self.role.currentData()))
            self.display(self.frames,index)
            self.note.setText('已保存修正：'+self.frames[index].filename+'\n下载并处理、使用本地目录都会应用这条记录。')
        except Exception as exc:QtWidgets.QMessageBox.warning(self,'修正未保存',str(exc))

    def restore_record(self):
        index=self.table.currentRow()
        if index<0:return
        frame=self.frames[index]
        try:
            save_file_correction(self.frame_path(frame),None)
            if frame.path is not None:
                self.frames[index]=local_frame(frame.path)
            self.display(self.frames,index)
            self.note.setText('已恢复原始信息：'+frame.filename)
        except Exception as exc:QtWidgets.QMessageBox.warning(self,'恢复失败',str(exc))


class ObservationRequest(PlotWindow):
    def __init__(self,day=None,target=None):
        super().__init__('LJT 光谱：下载并处理')
        self.canvas.hide();self.toolbar.hide();self.mode='download';self.local_dir=None
        self.layout.addStretch(1)
        form_box=QtWidgets.QWidget();form_box.setObjectName('observationForm')
        form_box.setMinimumWidth(min(760,window_geometry().width()-48));form_box.setMaximumWidth(840)
        form_box.setStyleSheet('QWidget#observationForm { background: #ffffff; border: 1px solid #d4dbe5; border-radius: 12px; } '
            'QLabel { font-size: 20px; } QLineEdit { font-size: 20px; min-height: 44px; padding: 2px 8px; border: 1px solid #b9c5d3; border-radius: 5px; }')
        box=QtWidgets.QVBoxLayout(form_box);box.setContentsMargins(28,28,28,28);box.setSpacing(20)
        form=QtWidgets.QFormLayout();form.setHorizontalSpacing(20);form.setVerticalSpacing(20)
        form.setFieldGrowthPolicy(QtWidgets.QFormLayout.AllNonFixedFieldsGrow)
        form.setLabelAlignment(QtCore.Qt.AlignRight|QtCore.Qt.AlignVCenter)
        self.day=ObservationDateInput(QtCore.QDate.currentDate().addDays(-1),multiple=True)
        if day:self.day.editor.setPlainText(day)
        self.target=QtWidgets.QLineEdit(target or '')
        self.target.setPlaceholderText('2025ztn')
        self.day.button.setToolTip('首次选择替换默认日期，随后选择会追加日期。')
        form.addRow('观测日期',self.day);form.addRow('目标名称',self.target);box.addLayout(form)
        text=QtWidgets.QLabel('单目标多晚　输入多个日期，用空格、逗号或换行分隔，日历可追加日期。\n'
            '单晚多目标　例如 2026afsy 2026acxa，需使用相同狭缝和棱栅。')
        text.setWordWrap(True);text.setStyleSheet('font-size: 16px; color: #4d5968;');box.addWidget(text)
        self.layout.addWidget(form_box,0,QtCore.Qt.AlignHCenter);self.layout.addStretch(1)
        self.buttons([('使用本地 FITS 目录',self.use_local),('检查数据目录',self.correct_files)])
        self.set_primary(self.start,'下载并处理')
        self.back_button.hide()
        self.status.hide()

    def start(self):
        try:
            parse_target_names(self.target.text())
            observation_dates(self.day.text(),self.target.text())
        except ValueError as exc:
            QtWidgets.QMessageBox.information(self,'检查观测信息',str(exc));return
        self.accept()

    def use_local(self):
        try:
            if self.day.text():observation_dates(self.day.text(),self.target.text())
            if self.target.text().strip():parse_target_names(self.target.text())
        except ValueError as exc:
            QtWidgets.QMessageBox.information(self,'检查观测信息',str(exc));return
        directory=QtWidgets.QFileDialog.getExistingDirectory(self,'选择原始 FITS 目录',str(ROOT))
        if directory:self.mode='local';self.local_dir=Path(directory);self.accept()

    def correct_files(self):
        FileCorrectionDialog(self.day.date(),self).exec_()


class BusySpinner(QtWidgets.QWidget):
    def __init__(self):
        super().__init__();self.setFixedSize(72,72);self.angle=0
        self.timer=QtCore.QTimer(self);self.timer.setInterval(70);self.timer.timeout.connect(self.advance)

    def advance(self):self.angle=(self.angle+1)%12;self.update()
    def showEvent(self,event):self.timer.start();super().showEvent(event)
    def hideEvent(self,event):self.timer.stop();super().hideEvent(event)
    def paintEvent(self,event):
        painter=QtGui.QPainter(self);painter.setRenderHint(QtGui.QPainter.Antialiasing)
        painter.translate(self.width()/2,self.height()/2)
        for i in range(12):
            painter.save();painter.rotate(i*30)
            color=QtGui.QColor('#1684f8');color.setAlpha(40+int(((i-self.angle)%12)/11*215))
            painter.setPen(QtCore.Qt.NoPen);painter.setBrush(color);painter.drawEllipse(QtCore.QRectF(-4,-29,8,8));painter.restore()


class BusyPage(PlotWindow):
    def __init__(self,cancel):
        super().__init__('正在处理');self.canvas.hide();self.toolbar.hide()
        self.layout.addStretch(1);self.spinner=BusySpinner()
        self.layout.addWidget(self.spinner,0,QtCore.Qt.AlignHCenter)
        self.stage=QtWidgets.QLabel();self.stage.setAlignment(QtCore.Qt.AlignCenter);self.stage.setWordWrap(True)
        self.stage.setStyleSheet('font-size: 17px; padding: 12px;')
        self.layout.addWidget(self.stage);self.layout.addSpacing(16)
        self.status.setAlignment(QtCore.Qt.AlignCenter);self.status.setFixedHeight(36)
        self.status.setStyleSheet('font-size: 14px; color: #626a75;')
        self.layout.addWidget(self.status);self.layout.addStretch(1)
        self.adopt.setText('处理中…');self.adopt.setEnabled(False);self.back_button.hide();self._cancel_callback=cancel
        self.status.setText('计算和下载在后台进行；完成后会自动进入下一步。')
        self.set_stage('准备处理')

    def set_stage(self,message):self.stage.setText(f'正在运行：{message}\n请稍等…')


class BackgroundTask(QtCore.QObject):
    finished=QtCore.pyqtSignal(object,object)
    def __init__(self,function):super().__init__();self.function=function
    @QtCore.pyqtSlot()
    def run(self):
        try:result=self.function()
        except Exception as exc:self.finished.emit(None,exc)
        else:self.finished.emit(result,None)


class GuiBridge(QtCore.QObject):
    requested=QtCore.pyqtSignal(object)
    progress=QtCore.pyqtSignal(str)
    def __init__(self):
        super().__init__();self.cancelled=threading.Event();self.last_progress=None
        self.prefix='';self.history=[];self.cursor=0;self.replay_limit=0;self.active_index=None;self.pending_state=None;self.last_state=None
    def rewind(self,index):
        self.cursor=0;self.replay_limit=index;self.active_index=None
    def replaying(self,function):
        i=self.cursor
        return (i<self.replay_limit and i<len(self.history) and self.history[i]['accepted']
                and self.history[i]['name']==function.__name__)
    def step(self,function,*args):
        self.check()
        index=self.cursor;self.cursor+=1;name=function.__name__
        if index<len(self.history) and self.history[index]['name']!=name:del self.history[index:]
        if index==len(self.history):self.history.append(dict(name=name,state=None,accepted=False))
        entry=self.history[index]
        if index<self.replay_limit and entry['accepted']:return deepcopy(entry['value'])
        self.active_index=index;self.pending_state=deepcopy(entry['state']);self.last_state=None
        try:value=self.call(function,*args)
        except Exception:
            if self.last_state is not None:entry['state']=self.last_state
            raise
        if entry['accepted'] and pickle.dumps(entry['value'],protocol=5)!=pickle.dumps(value,protocol=5):
            del self.history[index+1:]
        self.history[index]=dict(name=name,state=self.last_state,accepted=True,value=deepcopy(value))
        return value
    def check(self):
        if self.cancelled.is_set():raise Cancelled('处理已取消。')
    def update(self,message):
        self.check();message=str(message)
        chunk=re.match(r'下载 (.+?)：[0-9.]+ MB',message)
        if chunk:message='下载：'+chunk.group(1)
        if message!=self.last_progress:self.last_progress=message;self.progress.emit(self.prefix+message)
    def call(self,function,*args,**kwargs):
        self.check()
        request=dict(function=function,args=args,kwargs=kwargs,event=threading.Event(),value=None,error=None)
        self.requested.emit(request)
        # GUI cancellation closes the current panel; wait for it to unwind before releasing the worker.
        while not request['event'].wait(.1):pass
        if request['error'] is not None:raise request['error']
        self.check();return request['value']


@dataclass
class Night:
    date: str
    inputs: ReductionInputs | None = None
    history: list = field(default_factory=list)
    spectrum: tuple | None = None


def series_margins(figure):
    width,height=figure.get_size_inches()
    figure.subplots_adjust(left=.075,right=min(.84,1-1.64/max(4,width)),top=1-.55/max(height,2),bottom=.58/max(height,2))


def draw_series(figure,target,spectra):
    """Plot the exported first bands on their own wavelength grids, oldest first."""
    ax=figure.subplots()
    series_margins(figure)
    ax.set_title(f'{target}   /   LJT · YFOSC',loc='left',pad=16,fontsize=15,weight='bold',color='#192e48')
    trans=ax.get_yaxis_transform()
    for i,(day,(wave,flux,grism)) in enumerate(sorted(spectra.items())):
        valid=np.isfinite(wave)&np.isfinite(flux)
        low,high=np.min(flux[valid]),np.max(flux[valid])
        y=len(spectra)-1-i
        color=('#15579b','#05776f','#714593')[i%3]
        level=(flux-low)/(high-low)-.5 if high>low else flux-low
        ax.plot(wave,y+.9*level,color=color,lw=.75)
        label=datetime.strptime(day,'%Y%m%d').strftime('%Y-%m-%d')
        ax.text(1.015,y,f'{label}   {grism}',transform=trans,va='center',fontsize=10,color=color,weight='bold')
        if y:ax.axhline(y-.5,lw=.6,color='#e3e9ef',zorder=0)
    ax.set(ylim=(-.55,len(spectra)-.45),yticks=[],xlabel='Observed wavelength (Å)',
           ylabel='Normalized flux + offset')
    ax.margins(x=.01);ax.grid(axis='x',color='#e3e9ef',lw=.65)
    ax.spines[['top','left','right']].set_visible(False)
    ax.spines['bottom'].set_color('#a4b3c2')
    ax.tick_params(colors='#435b73')


def save_series(target,spectra):
    from matplotlib.backends.backend_agg import FigureCanvasAgg
    figure=Figure(figsize=(12,max(5,1.15*len(spectra)+1.6)))
    FigureCanvasAgg(figure)
    draw_series(figure,target,spectra)
    stem=f'{clean_name(target)}_{min(spectra)}_{max(spectra)}_sequence'
    OUT_DIR.mkdir(parents=True,exist_ok=True)
    with TemporaryDirectory(dir=OUT_DIR) as tmp:
        for ext in ('pdf','png'):
            figure.savefig(Path(tmp)/f'{stem}.{ext}',dpi=180,bbox_inches='tight')
        for path in Path(tmp).iterdir():os.replace(path,OUT_DIR/path.name)
    return stem


class SequenceWindow(PlotWindow):
    def __init__(self,target,spectra):
        super().__init__('光谱序列 · '+target)
        self.target=target;self.spectra=spectra
        self.figure.set_layout_engine(None)
        self.canvas.mpl_connect('resize_event',lambda _:series_margins(self.figure))
        self.days=sorted(spectra)
        self.page_size=max(3,(self.height()-230)//78)
        if len(self.days)>self.page_size:
            self.buttons([('上一组日期',lambda:self.show_dates(self.begin-self.page_size)),
                          ('下一组日期',lambda:self.show_dates(self.begin+self.page_size))])
        self.show_dates(0)

    def show_dates(self,begin):
        self.begin=begin;end=min(begin+self.page_size,len(self.days))
        self.figure.clear();self.toolbar.update()
        draw_series(self.figure,self.target,{d:self.spectra[d] for d in self.days[begin:end]})
        self.canvas.draw_idle()
        if self.action_buttons:
            self.action_buttons['上一组日期'].setEnabled(begin>0)
            self.action_buttons['下一组日期'].setEnabled(end<len(self.days))
        self.standard_details.setText(f'观测夜 {begin+1}–{end} / {len(self.days)}　　按日期从上到下排列，每晚独立归一化，仅用于比较谱形。')
        self.standard_details.show()


def night_failure(day,reason):
    box=QtWidgets.QMessageBox(_WORKFLOW_HOST)
    box.setWindowTitle('多晚处理');box.setText(f'{day} 未完成');box.setInformativeText(reason)
    retry=box.addButton('重试当晚',QtWidgets.QMessageBox.AcceptRole)
    skip=box.addButton('跳过当晚',QtWidgets.QMessageBox.ActionRole)
    box.addButton('停止处理',QtWidgets.QMessageBox.RejectRole);box.exec_()
    if box.clickedButton() is retry:return 'retry'
    if box.clickedButton() is skip:return 'skip'
    raise Cancelled('已停止，已导出的光谱保留。')


class WorkflowWindow(QtWidgets.QMainWindow):
    def __init__(self,args):
        super().__init__()
        global _WORKFLOW_HOST
        _WORKFLOW_HOST=self
        self.args=args;self.setWindowTitle('LJT 光谱处理');self.setGeometry(window_geometry())
        self.stack=QtWidgets.QStackedWidget();self.setCentralWidget(self.stack)
        self.bridge=GuiBridge();self.bridge.requested.connect(self.ui_request)
        self.busy=BusyPage(self.cancel);self.stack.addWidget(self.busy)
        self.bridge.progress.connect(self.busy.set_stage)
        self.interactive_panel=None;self.thread=None;self.worker=None;self.aux_threads=[]
        self.outcome=None;self.close_requested=False;self.exit_code=0;self.request_page=None;self.message_page=None
        self.nights=[];self.night_index=0;self.reduction_cache=None;self.last_job=None;self.resuming=False
        if args.local is not None or (args.date and args.target):
            self.stack.setCurrentWidget(self.busy)
            QtCore.QTimer.singleShot(0,lambda:self.start_job(args.date,args.target,args.local))
        else:self.show_request()

    def mount(self,panel):
        panel.setWindowFlags(QtCore.Qt.Widget)
        if self.stack.indexOf(panel)<0:self.stack.addWidget(panel)
        self.stack.setCurrentWidget(panel);panel.show()
        self.setWindowTitle('LJT 光谱处理 | '+self.bridge.prefix+panel.windowTitle())

    def show_request(self):
        self.bridge.cancelled.clear();self.bridge.prefix='';self.bridge.last_progress=None
        self.reduction_cache=None;self.nights=[];self.bridge.history=[]
        if self.message_page is not None:self.stack.removeWidget(self.message_page);self.message_page.deleteLater();self.message_page=None
        day,target,_=self.last_job or (self.args.date,self.args.target,None)
        self.request_page=ObservationRequest(day,target)
        self.request_page.accepted.connect(self.request_accepted);self.request_page.rejected.connect(self.close)
        self.mount(self.request_page)

    def request_accepted(self):
        page=self.request_page
        target=page.target.text().strip();day=page.day.text()
        local=page.local_dir if page.mode=='local' else None
        self.stack.removeWidget(page);page.deleteLater();self.request_page=None
        self.start_job(day,target,local)

    def show_busy(self,message=None):
        if message:self.busy.set_stage(message)
        self.busy.cancel_button.setEnabled(True);self.mount(self.busy)

    @QtCore.pyqtSlot(object)
    def ui_request(self,request):
        try:
            self.bridge.check();request['value']=request['function'](*request['args'],**request['kwargs'])
        except Exception as exc:request['error']=exc
        finally:request['event'].set()

    def exec_panel(self,panel):
        self.bridge.check();loop=QtCore.QEventLoop()
        self.interactive_panel=panel;restore_panel_navigation(panel,self.bridge.pending_state)
        panel.back_button.setEnabled(True);self.mount(panel)
        panel.finished.connect(loop.quit)
        loop.exec_()
        panel.finished.disconnect(loop.quit)
        result=panel.result();back=panel.navigation_back
        self.bridge.last_state=panel_navigation_state(panel);self.interactive_panel=None
        self.show_busy('正在停止当前处理' if self.bridge.cancelled.is_set() else '准备下一步')
        if self.bridge.cancelled.is_set():self.busy.cancel_button.setEnabled(False)
        self.stack.removeWidget(panel)
        panel.figure.clear()
        if hasattr(panel,'image'):panel.image=None
        if hasattr(panel,'prepared'):panel.prepared=None
        panel.deleteLater()
        if back:
            index=(self.bridge.active_index or 0)-1
            if isinstance(panel,RectificationWindow):
                while index>=0 and self.bridge.history[index]['name']=='show_rectification':index-=1
            raise BackRequested(index)
        return result

    def start_job(self,day,target,local,resume=False):
        if self.thread is not None:return
        self.resuming=resume;self.last_job=(day,target,local)
        if not resume:
            self.bridge.history=[];self.bridge.rewind(0);self.nights=[];self.night_index=0;self.reduction_cache=ReductionCache()
        self.bridge.cancelled.clear();self.outcome=None;self.show_busy('读取原始数据')
        self.thread=QtCore.QThread(self);self.worker=BackgroundTask(lambda:self.run_job(day,target,local))
        self.worker.moveToThread(self.thread);self.thread.started.connect(self.worker.run)
        self.worker.finished.connect(self.record_outcome);self.worker.finished.connect(self.thread.quit)
        self.worker.finished.connect(self.worker.deleteLater);self.thread.finished.connect(self.job_finished)
        self.thread.start()

    def run_job(self,day,target,local):
        bridge=self.bridge
        if not self.resuming:
            days=observation_dates(day,target) if day or local is None else ['']
            if local is None or target:parse_target_names(target)
            self.nights=[Night(d) for d in days]
        batch=len(self.nights)>1
        # Validate the archive settings before clearing the previous download.
        archive = Archive(status=bridge.update) if local is None else None
        with (download_workspace(RAW_CACHE_DIR,clear=not self.resuming) if local is None else nullcontext()):
            while self.night_index<len(self.nights):
                bridge.check()
                night=self.nights[self.night_index]
                bridge.history=night.history
                bridge.prefix=f'{night.date}  ·  {self.night_index+1}/{len(self.nights)}　' if batch else ''
                try:
                    if night.inputs is None:
                        bridge.update('读取本地文件' if local is not None else '搜索与下载原始数据')
                        folder=RAW_CACHE_DIR/night.date if batch else RAW_CACHE_DIR
                        kwargs=dict(choose=choose_metadata,choose_file=choose_reference_file,min_exptime=SCIENCE_EXPTIME_MIN)
                        if local is None:
                            inputs=download_inputs(night.date,target,STANDARD_CATALOG_DIR,folder,archive=archive,
                                radius=self.args.search_days,standard_resolver=resolve_missing_standard,**kwargs)
                        else:
                            source=local/night.date if batch and (local/night.date).is_dir() else local
                            inputs=discover_local(source,STANDARD_CATALOG_DIR,target=target or SCIENCE_NAME,
                                standard=STANDARD_NAME,night=night.date if batch else None,**kwargs)
                        if batch and any(observing_day(local_frame(p))!=night.date for p in inputs.science):
                            raise ValueError('科学曝光与请求的观测夜不一致，请检查文件名与日期。')
                        inputs.cache_dir=folder
                        night.inputs=inputs
                    exports=self.reduce_night(night.inputs)
                    if batch:
                        index=_choose(f'{night.date}：选择加入序列的目标谱迹',[p.name for p,_,_ in exports],choose_metadata)
                        _,wave,flux=exports[index]
                        if np.count_nonzero(np.isfinite(wave)&np.isfinite(flux))<2:
                            raise ValueError('导出光谱的有效数据不足。')
                        night.spectrum=(wave,flux,night.inputs.config.grism)
                except BackRequested:
                    if self.night_index==0:raise
                    self.night_index-=1
                    while self.night_index>0 and not self.nights[self.night_index].history:self.night_index-=1
                    if not self.nights[self.night_index].history:raise
                    bridge.rewind(len(self.nights[self.night_index].history)-1)
                    self.reduction_cache=ReductionCache()
                    continue
                except Cancelled:raise
                except Exception as exc:
                    if not batch:raise
                    decision=bridge.call(night_failure,night.date,str(exc))
                    if decision=='retry':
                        if archive is not None:archive.cache.clear()
                        bridge.rewind(max(0,len(bridge.history)-1))
                        continue
                    night.spectrum=None
                if self.night_index+1==len(self.nights):break
                self.night_index+=1
                self.reduction_cache=ReductionCache()
                bridge.rewind(0)
            bridge.check()
        if not batch:return '处理完成，科学光谱 FITS 和 DAT 已保存。'
        bridge.prefix=''
        spectra={n.date:n.spectrum for n in self.nights if n.spectrum is not None}
        skipped=[n.date for n in self.nights if n.spectrum is None]
        message=f'完成 {len(spectra)}/{len(self.nights)} 晚'
        if skipped:message+='，跳过 '+ '、'.join(skipped)
        if len(spectra)<2:return message+'。至少需要两晚有效光谱才能生成序列图。'
        bridge.update('绘制光谱序列')
        label=parse_target_names(target)[0]
        stem=save_series(label,spectra)
        return label,spectra,message+f'。序列图已保存到 final_spectra/{stem}.png 和同名 PDF。'

    def reduce_night(self,inputs):
        bridge=self.bridge
        def select(image,title,aperture,sky_outer,noise=None,reference_traces=None):
            if bridge.replaying(choose_spectrum):return bridge.step(choose_spectrum)
            bridge.update('自动选取谱迹和背景：'+title)
            prepared=prepare_trace_data(image,noise=noise)
            initial=None;error=None
            try:
                initial=automatic_extraction(image,prepared,title,aperture,sky_outer)
                initial=finish_horne_extraction(image,prepared,initial)
            except (ValueError,RuntimeError) as exc:error=str(exc)
            return bridge.step(choose_spectrum,image,title,aperture,sky_outer,prepared,initial,error,working,reference_traces)
        def adjust(wave,flux,cps,selection,template,header,title):
            if bridge.replaying(adjust_absorption):return bridge.step(adjust_absorption)
            bridge.update('自动拟合大气吸收：'+title)
            fit=fit_telluric(wave,flux,selection['counts'],selection['error'],template,float(header['AIRMASS']))
            return bridge.step(adjust_absorption,wave,flux,cps,selection,template,header,title,fit)
        while True:
            bridge.cursor=0;working=deepcopy(inputs);exports=[]
            try:
                run_reduction(select,adjust,lambda w,f,name:exports.append((OUT_DIR/name,w,f)),
                    inputs=working,cache=self.reduction_cache,select_science=select,progress=bridge.update,
                    review_output=partial(bridge.step,show_final),review_sensitivity=partial(bridge.step,choose_sensitivity),
                    review_alignment=partial(bridge.step,show_alignment),review_calibrations=partial(bridge.step,show_calibrations),
                    review_wavelength=lambda spectrum,solution,error,title,path:bridge.step(show_wavelength,spectrum,solution,error,title,working,path),
                    review_rectification=lambda arc,bundle,error,title,path:bridge.step(show_rectification,arc,bundle,error,title,working,path))
                return exports
            except BackRequested as request:
                if request.index<0:raise
                bridge.rewind(request.index);bridge.update('返回上一步，恢复已有参数')

    def resume_last_step(self):
        if not self.last_job or not self.nights:return
        while self.night_index>0 and not self.nights[self.night_index].history:
            self.night_index-=1;self.reduction_cache=ReductionCache()
        self.bridge.history=self.nights[self.night_index].history
        self.bridge.rewind(max(0,len(self.bridge.history)-1))
        if self.message_page is not None:
            self.stack.removeWidget(self.message_page);self.message_page.deleteLater();self.message_page=None
        self.start_job(*self.last_job,resume=True)

    def record_outcome(self,value,error):self.outcome=(value,error)

    def job_finished(self):
        thread=self.thread;self.thread=None;self.worker=None;thread.deleteLater()
        value,error=self.outcome or (None,RuntimeError('后台任务未返回结果。'))
        if self.close_requested:self.close();return
        if isinstance(error,BackRequested):self.show_request();return
        self.bridge.prefix=''
        if error is not None:
            if isinstance(error,Cancelled):message=str(error);self.exit_code=0
            else:
                import traceback
                traceback.print_exception(type(error),error,error.__traceback__)
                message='处理停止：'+str(error);self.exit_code=1
        else:message=value;self.exit_code=0
        if error is None and isinstance(value,tuple):
            target,spectra,message=value
            page=SequenceWindow(target,spectra)
            page.status.setText(message)
        else:
            page=PlotWindow('处理完成' if error is None else '处理停止')
            page.canvas.hide();page.toolbar.hide();page.layout.addStretch(1)
            label=QtWidgets.QLabel(message);label.setAlignment(QtCore.Qt.AlignCenter);label.setWordWrap(True);label.setStyleSheet('font-size: 17px;')
            page.layout.addWidget(label);page.layout.addStretch(1)
            page.status.setText('raw_cache 保留至下次下载任务，最终科学光谱保存在 final_spectra。')
        page.back_button.setEnabled(any(n.history for n in self.nights))
        page.back_button.clicked.disconnect();page.back_button.clicked.connect(self.resume_last_step)
        page.set_primary(self.show_request,'开始新任务');page._cancel_callback=self.close;page.cancel_button.setText('关闭')
        self.message_page=page;self.mount(page)

    def run_background(self,function,message):
        """Temporary background work, e.g. replacing a calibration file from another date."""
        panel=self.stack.currentWidget();self.show_busy(message)
        thread=QtCore.QThread(self);worker=BackgroundTask(function);worker.moveToThread(thread)
        loop=QtCore.QEventLoop();result=[]
        def finished(value,error):result.append((value,error));loop.quit()
        worker.finished.connect(finished);worker.finished.connect(thread.quit);worker.finished.connect(worker.deleteLater)
        thread.started.connect(worker.run);self.aux_threads.append((thread,worker))
        thread.start();loop.exec_()
        # The task has finished; allow its thread event loop to exit without blocking paint events.
        while thread.isRunning():
            stop=QtCore.QEventLoop();QtCore.QTimer.singleShot(10,stop.quit);stop.exec_()
        self.aux_threads=[pair for pair in self.aux_threads if pair[0] is not thread];thread.deleteLater()
        if not self.bridge.cancelled.is_set():self.mount(panel)
        value,error=result[0]
        if error is not None:raise error
        self.bridge.check();return value

    def cancel(self):
        self.bridge.cancelled.set()
        if self.interactive_panel is not None:self.interactive_panel.reject()
        modal=QtWidgets.QApplication.activeModalWidget()
        if modal is not None and hasattr(modal,'reject'):modal.reject()
        self.show_busy('正在停止当前处理');self.busy.cancel_button.setEnabled(False)

    def closeEvent(self,event):
        global _WORKFLOW_HOST
        if self.thread is not None or self.aux_threads:
            self.close_requested=True;self.cancel();event.ignore();return
        _WORKFLOW_HOST=None;event.accept();QtWidgets.QApplication.instance().quit()


def main():
    import argparse
    parser=argparse.ArgumentParser(description='按日期/目标下载 LJT 光谱和匹配定标，再进行交互处理。')
    parser.add_argument('--date',help='观测日期 YYYYMMDD，单目标可输入多个，例如 "20251026 20251108"')
    parser.add_argument('--target','--targets',dest='target',help='多个目标用空格分隔并整体加引号，例如 "2026afsy 2026acxa"；同一目标有多张曝光时询问是否叠加')
    parser.add_argument('--local',type=Path,help='直接使用已有 FITS 目录（不联网）')
    parser.add_argument('--search-days',type=int,default=STANDARD_SEARCH_DAYS,help='标准星与缺失定标的前后搜索天数')
    parser.add_argument('--plan',action='store_true',help='只读取下载页面并列出筛选方案，不下载、不启动图形窗口')
    args=parser.parse_args()
    if not 0<=args.search_days<=365:parser.error('--search-days 需为 0–365。')
    try:
        days=observation_dates(args.date,args.target) if args.date else []
        if args.target:parse_target_names(args.target)
    except ValueError as exc:parser.error(str(exc))
    if args.plan:
        if not args.date or not args.target:parser.error('--plan 需要 --date 和 --target。')
        try:
            archive=Archive()
            plans=[download_inputs(day,args.target,STANDARD_CATALOG_DIR,RAW_CACHE_DIR,archive=archive,
                radius=args.search_days,min_exptime=SCIENCE_EXPTIME_MIN,dry_run=True) for day in days]
            plan=plans[0] if len(plans)==1 else plans
            print(json.dumps(plan,ensure_ascii=False,indent=2));return 0
        except Exception as exc:
            print(f'筛选未完成：{exc}',file=sys.stderr);return 1
    app=QtWidgets.QApplication.instance() or QtWidgets.QApplication(sys.argv[:1])
    app.setQuitOnLastWindowClosed(False)
    window=WorkflowWindow(args);window.show();app.exec_()
    return window.exit_code


if __name__=='__main__':sys.exit(main())
