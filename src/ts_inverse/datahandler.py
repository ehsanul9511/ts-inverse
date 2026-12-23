from distutils.util import strtobool
import datetime
import glob
import os
from pandas import Series
import torch
from torch.utils.data import Dataset, ConcatDataset
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
import matplotlib.pyplot as plt

from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter

ETT_STAMP_PREFIX = "stamp_"

BEIJING_STATIONS = [
    "Aotizhongxin",
    "Changping",
    "Dingling",
    "Dongsi",
    "Guanyuan",
    "Gucheng",
    "Huairou",
    "Nongzhanguan",
    "Shunyi",
    "Tiantan",
    "Wanliu",
    "Wanshouxigong",
]

BEIJING_NUMERIC_COLS = [
    "PM2.5",
    "PM10",
    "SO2",
    "NO2",
    "CO",
    "O3",
    "TEMP",
    "PRES",
    "DEWP",
    "RAIN",
    "WSPM",
]

_BEIJING_INNER_DIR = "PRSA_Data_20130301-20170228"


def _build_time_stamp(date, timeenc=0, freq="h", minute_level=False):
    """Build calendar or timeF stamp dataframe prefixed with ETT_STAMP_PREFIX."""
    if timeenc == 0:
        stamp = pd.DataFrame(
            {
                "month": date.dt.month,
                "day": date.dt.day,
                "weekday": date.dt.weekday,
                "hour": date.dt.hour,
            }
        )
        if minute_level:
            stamp["minute"] = date.dt.minute // 15
    elif timeenc == 1:
        # NOTE: time_features is not imported in this module (same as the
        # original classes). Import it from the iTransformer utils if needed.
        arr = time_features(pd.to_datetime(date.values), freq=freq).transpose(1, 0)
        stamp = pd.DataFrame(arr)
    else:
        raise ValueError(f"Unknown timeenc {timeenc!r}")

    stamp.columns = [f"{ETT_STAMP_PREFIX}{c}" for c in stamp.columns]
    return stamp.reset_index(drop=True)


def load_ett_dataframe(
    root_path,
    data_path,
    flag="train",
    seq_len=96,
    features="M",
    target="OT",
    scale=True,
    timeenc=0,
    freq="h",
    minute_level=False,
):
    """
    Dataframe version of Dataset_ETT_*.__read_data__.

    Returns (frame, scaler). `frame` holds the scaled feature columns followed
    by the time-stamp columns (all prefixed with ETT_STAMP_PREFIX), for the
    requested split only, sorted by date.

    Borders follow the iTransformer data_loader:
      hourly : 12/4/4 months of 30 days * 24 h
      minute : same, times 4 (15-minute sampling)
    """
    assert flag in ["train", "test", "val"]
    set_type = {"train": 0, "val": 1, "test": 2}[flag]

    unit = 30 * 24 * (4 if minute_level else 1)  # one "month" in rows
    border1s = [0, 12 * unit - seq_len, 12 * unit + 4 * unit - seq_len]
    border2s = [12 * unit, 12 * unit + 4 * unit, 12 * unit + 8 * unit]
    border1, border2 = border1s[set_type], border2s[set_type]

    df_raw = pd.read_csv(os.path.join(root_path, data_path))

    if features in ("M", "MS"):
        df_data = df_raw[df_raw.columns[1:]]
    elif features == "S":
        df_data = df_raw[[target]]
    else:
        raise ValueError(f"Unknown features mode {features!r}")

    # Scaler is always fit on the train split only (rows border1s[0]:border2s[0]).
    scaler = StandardScaler()
    if scale:
        scaler.fit(df_data[border1s[0]:border2s[0]].values)
        values = scaler.transform(df_data.values)
    else:
        values = df_data.values

    frame = pd.DataFrame(values, columns=df_data.columns)
    frame["date"] = pd.to_datetime(df_raw["date"])

    # Slice the split, then sort the WHOLE frame (features + date together)
    # so data and time stamps can never fall out of alignment.
    frame = (
        frame.iloc[border1:border2]
        .sort_values("date", kind="stable")
        .reset_index(drop=True)
    )

    # Time stamps are built from the sorted dates, then the date column is dropped.
    stamp = _build_time_stamp(frame["date"], timeenc=timeenc, freq=freq, minute_level=minute_level)
    frame = pd.concat([frame.drop(columns=["date"]), stamp], axis=1)
    return frame, scaler


def split_dataframe_equally(frame, num_clients):
    """Split into `num_clients` contiguous, equal-length dataframes.

    Contiguous (not shuffled) so sliding windows stay valid inside each client.
    Up to num_clients - 1 trailing rows are dropped so all clients are equal.
    """
    if num_clients < 1:
        raise ValueError("num_clients must be >= 1.")
    rows_per_client = len(frame) // num_clients
    if rows_per_client == 0:
        raise ValueError(
            f"Cannot split {len(frame)} rows into {num_clients} clients."
        )
    return [
        frame.iloc[i * rows_per_client:(i + 1) * rows_per_client].reset_index(drop=True)
        for i in range(num_clients)
    ]

class _ETTFromDataFrameMixin:
    """Dataframe -> Dataset constructor (the final block of __read_data__)."""

    def _build_from_dataframe(self, dataframe, scaler=None):
        stamp_cols = [c for c in dataframe.columns if str(c).startswith(ETT_STAMP_PREFIX)]
        data_cols = [c for c in dataframe.columns if c not in stamp_cols]

        self.scaler = scaler if scaler is not None else StandardScaler()
        self.data_x = dataframe[data_cols].values
        self.data_y = dataframe[data_cols].values
        self.data_stamp = dataframe[stamp_cols].values

class Dataset_ETT_hour(_ETTFromDataFrameMixin, Dataset):
    def __init__(self, root_path, flag='train', size=None,
                 features='S', data_path='ETTh1.csv',
                 target='OT', scale=True, timeenc=0, freq='h', dataframe=None, scaler=None):
        # size [seq_len, label_len, pred_len]
        # info
        if size == None:
            self.seq_len = 24 * 4 * 4
            self.label_len = 24 * 4
            self.pred_len = 24 * 4
        else:
            self.seq_len = size[0]
            self.label_len = size[1]
            self.pred_len = size[2]
        # init
        assert flag in ['train', 'test', 'val']
        type_map = {'train': 0, 'val': 1, 'test': 2}
        self.set_type = type_map[flag]
 
        self.features = features
        self.target = target
        self.scale = scale
        self.timeenc = timeenc
        self.freq = freq
 
        self.root_path = root_path
        self.data_path = data_path
        if dataframe is not None:
            self._build_from_dataframe(dataframe, scaler)
        else:
            self.__read_data__()
 
    def __read_data__(self):
        self.scaler = StandardScaler()
        df_raw = pd.read_csv(os.path.join(self.root_path,
                                          self.data_path))
 
        border1s = [0, 12 * 30 * 24 - self.seq_len, 12 * 30 * 24 + 4 * 30 * 24 - self.seq_len]
        border2s = [12 * 30 * 24, 12 * 30 * 24 + 4 * 30 * 24, 12 * 30 * 24 + 8 * 30 * 24]
        border1 = border1s[self.set_type]
        border2 = border2s[self.set_type]
 
        if self.features == 'M' or self.features == 'MS':
            cols_data = df_raw.columns[1:]
            df_data = df_raw[cols_data]
        elif self.features == 'S':
            df_data = df_raw[[self.target]]
 
        if self.scale:
            train_data = df_data[border1s[0]:border2s[0]]
            self.scaler.fit(train_data.values)
            data = self.scaler.transform(df_data.values)
        else:
            data = df_data.values
 
        df_stamp = df_raw[['date']][border1:border2]
        df_stamp['date'] = pd.to_datetime(df_stamp.date)
        if self.timeenc == 0:
            df_stamp['month'] = df_stamp.date.apply(lambda row: row.month)
            df_stamp['day'] = df_stamp.date.apply(lambda row: row.day)
            df_stamp['weekday'] = df_stamp.date.apply(lambda row: row.weekday())
            df_stamp['hour'] = df_stamp.date.apply(lambda row: row.hour)
            data_stamp = df_stamp.drop(['date'], axis=1).values
        elif self.timeenc == 1:
            data_stamp = time_features(pd.to_datetime(df_stamp['date'].values), freq=self.freq)
            data_stamp = data_stamp.transpose(1, 0)
 
 
        self.data_x = data[border1:border2]
        self.data_y = data[border1:border2]
        self.data_stamp = data_stamp
 
    def __getitem__(self, index):
        s_begin = index
        s_end = s_begin + self.seq_len
        r_begin = s_end - self.label_len
        r_end = r_begin + self.label_len + self.pred_len
 
        seq_x = self.data_x[s_begin:s_end]
        seq_y = self.data_y[r_begin:r_end]
        seq_x_mark = self.data_stamp[s_begin:s_end]
        seq_y_mark = self.data_stamp[r_begin:r_end]
 
        return seq_x, seq_y, seq_x_mark, seq_y_mark
 
    def __len__(self):
        return len(self.data_x) - self.seq_len - self.pred_len + 1
 
    def inverse_transform(self, data):
        return self.scaler.inverse_transform(data)
 
 
class Dataset_ETT_minute(_ETTFromDataFrameMixin, Dataset):
    def __init__(self, root_path, flag='train', size=None,
                 features='S', data_path='ETTm1.csv',
                 target='OT', scale=True, timeenc=0, freq='t', dataframe=None, scaler=None):
        # size [seq_len, label_len, pred_len]
        # info
        if size == None:
            self.seq_len = 24 * 4 * 4
            self.label_len = 24 * 4
            self.pred_len = 24 * 4
        else:
            self.seq_len = size[0]
            self.label_len = size[1]
            self.pred_len = size[2]
        # init
        assert flag in ['train', 'test', 'val']
        type_map = {'train': 0, 'val': 1, 'test': 2}
        self.set_type = type_map[flag]
 
        self.features = features
        self.target = target
        self.scale = scale
        self.timeenc = timeenc
        self.freq = freq
 
        self.root_path = root_path
        self.data_path = data_path
        if dataframe is not None:
            self._build_from_dataframe(dataframe, scaler)
        else:
            self.__read_data__()
 
    def __read_data__(self):
        self.scaler = StandardScaler()
        df_raw = pd.read_csv(os.path.join(self.root_path,
                                          self.data_path))
 
        border1s = [0, 12 * 30 * 24 * 4 - self.seq_len, 12 * 30 * 24 * 4 + 4 * 30 * 24 * 4 - self.seq_len]
        border2s = [12 * 30 * 24 * 4, 12 * 30 * 24 * 4 + 4 * 30 * 24 * 4, 12 * 30 * 24 * 4 + 8 * 30 * 24 * 4]
        border1 = border1s[self.set_type]
        border2 = border2s[self.set_type]
 
        if self.features == 'M' or self.features == 'MS':
            cols_data = df_raw.columns[1:]
            df_data = df_raw[cols_data]
        elif self.features == 'S':
            df_data = df_raw[[self.target]]
 
        if self.scale:
            train_data = df_data[border1s[0]:border2s[0]]
            self.scaler.fit(train_data.values)
            data = self.scaler.transform(df_data.values)
        else:
            data = df_data.values
 
        df_stamp = df_raw[['date']][border1:border2]
        df_stamp['date'] = pd.to_datetime(df_stamp.date)
        if self.timeenc == 0:
            df_stamp['month'] = df_stamp.date.apply(lambda row: row.month)
            df_stamp['day'] = df_stamp.date.apply(lambda row: row.day)
            df_stamp['weekday'] = df_stamp.date.apply(lambda row: row.weekday())
            df_stamp['hour'] = df_stamp.date.apply(lambda row: row.hour)
            df_stamp['minute'] = df_stamp.date.apply(lambda row: row.minute)
            df_stamp['minute'] = df_stamp.minute.map(lambda x: x // 15)
            data_stamp = df_stamp.drop(['date'], axis=1).values
        elif self.timeenc == 1:
            data_stamp = time_features(pd.to_datetime(df_stamp['date'].values), freq=self.freq)
            data_stamp = data_stamp.transpose(1, 0)
 
        self.data_x = data[border1:border2]
        self.data_y = data[border1:border2]
        self.data_stamp = data_stamp
 
    def __getitem__(self, index):
        s_begin = index
        s_end = s_begin + self.seq_len
        r_begin = s_end - self.label_len
        r_end = r_begin + self.label_len + self.pred_len
 
        seq_x = self.data_x[s_begin:s_end]
        seq_y = self.data_y[r_begin:r_end]
        seq_x_mark = self.data_stamp[s_begin:s_end]
        seq_y_mark = self.data_stamp[r_begin:r_end]
 
        return seq_x, seq_y, seq_x_mark, seq_y_mark
 
    def __len__(self):
        return len(self.data_x) - self.seq_len - self.pred_len + 1
 
    def inverse_transform(self, data):
        return self.scaler.inverse_transform(data)
 
ETT_DATASET_CLASSES = {
    "ETTh1": Dataset_ETT_hour,
    "ETTh2": Dataset_ETT_hour,
    "ETTm1": Dataset_ETT_minute,
    "ETTm2": Dataset_ETT_minute,
}
 
def get_ett_dataset(
    dataset="ETTh1",
    root_path=None,
    data_path=None,
    seq_len=96,
    label_len=48,
    pred_len=96,
    features="M",
    target="OT",
    scale=True,
    timeenc=0,
    freq="h",
):
    """
    dataset: one of "ETTh1", "ETTh2" (hourly) or "ETTm1", "ETTm2" (15-min).
    root_path: directory containing the ETT csv file.
    data_path: csv filename; defaults to "<dataset>.csv" if not given.
    seq_len, label_len, pred_len: window sizes, mirroring `size` in the original data_provider/data_loader.py classes.
    features: 'S' (single target column), 'M' (all columns, multivariate in/out) or 'MS' (all columns in, single target out).
    target: name of the target column (used when features != 'M').
    scale: whether to standardize using train-split statistics.
    timeenc: 0 for simple calendar features, 1 for `time_features` encoding.
    freq: frequency string passed through to time_features / pred date range (e.g. 'h' for hourly, 't' for minute-level).
    """
    
    if root_path is None:
        raise ValueError("root_path must be specified for ETT dataset.")
 
    if dataset not in ETT_DATASET_CLASSES:
        raise ValueError(
            f"Unknown ETT dataset '{dataset}'. "
            f"Choose from {list(ETT_DATASET_CLASSES.keys())}."
        )
 
    dataset_class = ETT_DATASET_CLASSES[dataset]
 
    if data_path is None:
        data_path = f"{dataset}.csv"
 
    size = [seq_len, label_len, pred_len]
 
    common_kwargs = dict(
        root_path=root_path,
        size=size,
        features=features,
        data_path=data_path,
        target=target,
        scale=scale,
        timeenc=timeenc,
        freq=freq,
    )
 
    train_dataset = dataset_class(flag="train", **common_kwargs)
    validation_dataset = dataset_class(flag="val", **common_kwargs)
    test_dataset = dataset_class(flag="test", **common_kwargs)
 
    print(f"{dataset} training windows:", len(train_dataset))
    print(f"{dataset} validation windows:", len(validation_dataset))
    print(f"{dataset} test windows:", len(test_dataset))
 
    return [train_dataset], [validation_dataset], [test_dataset]

def get_ett_client_datasets(
    dataset="ETTh1",
    root_path=None,
    data_path=None,
    num_clients=10,
    seq_len=96,
    label_len=48,
    pred_len=96,
    features="M",
    target="OT",
    scale=True,
    timeenc=0,
    freq="h",
):
    """Split the ETT TRAIN split into `num_clients` equal datasets (one per FL client)."""
    if root_path is None:
        raise ValueError("root_path must be specified for ETT dataset.")
    if dataset not in ETT_DATASET_CLASSES:
        raise ValueError(
            f"Unknown ETT dataset '{dataset}'. "
            f"Choose from {list(ETT_DATASET_CLASSES.keys())}."
        )
    if data_path is None:
        data_path = f"{dataset}.csv"

    dataset_class = ETT_DATASET_CLASSES[dataset]
    minute_level = dataset_class is Dataset_ETT_minute

    frame, scaler = load_ett_dataframe(
        root_path=root_path, data_path=data_path, flag="train",
        seq_len=seq_len, features=features, target=target, scale=scale,
        timeenc=timeenc, freq=freq, minute_level=minute_level,
    )
    client_frames = split_dataframe_equally(frame, num_clients)

    min_rows = seq_len + pred_len
    if len(client_frames[0]) < min_rows:
        raise ValueError(
            f"Each client has {len(client_frames[0])} rows but needs at least "
            f"{min_rows} (seq_len + pred_len). Use fewer clients."
        )

    client_datasets = [
        dataset_class(
            root_path=root_path, flag="train", size=[seq_len, label_len, pred_len],
            features=features, data_path=data_path, target=target, scale=scale,
            timeenc=timeenc, freq=freq, dataframe=client_frame, scaler=scaler,
        )
        for client_frame in client_frames
    ]
    print(
        f"{dataset}: {num_clients} clients x {len(client_frames[0])} rows "
        f"-> {len(client_datasets[0])} windows per client"
    )
    return client_datasets


def _resolve_beijing_root_path(root_path=None):
    """Locate the Beijing Multi-Site Air Quality data directory when root_path is omitted."""
    if root_path is not None:
        return root_path
    candidates = [
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data", "BeijingMultiSiteAirQuality"),
        "./data/BeijingMultiSiteAirQuality",
        "../data/BeijingMultiSiteAirQuality",
        "../../data/BeijingMultiSiteAirQuality",
    ]
    for candidate in candidates:
        if os.path.isdir(candidate):
            return os.path.normpath(candidate)
    raise ValueError("root_path must be specified for Beijing air quality dataset.")


def _resolve_beijing_csv_path(root_path, station=None, data_path=None):
    """Resolve the CSV path for a Beijing monitoring station."""
    if data_path is not None:
        candidate = data_path if os.path.isabs(data_path) else os.path.join(root_path, data_path)
        if not os.path.isfile(candidate):
            nested = os.path.join(root_path, _BEIJING_INNER_DIR, data_path)
            if os.path.isfile(nested):
                return nested
            raise FileNotFoundError(f"Beijing CSV not found at {candidate!r}")
        return candidate

    if not station:
        raise ValueError("Either station or data_path must be specified for Beijing dataset.")

    station_map = {s.lower(): s for s in BEIJING_STATIONS}
    canonical_station = station_map.get(station.lower(), station)

    search_dirs = [root_path, os.path.join(root_path, _BEIJING_INNER_DIR)]
    for search_dir in search_dirs:
        exact = os.path.join(search_dir, f"PRSA_Data_{canonical_station}_20130301-20170228.csv")
        if os.path.isfile(exact):
            return exact
        matches = sorted(glob.glob(os.path.join(search_dir, f"PRSA_Data_{canonical_station}_*.csv")))
        if matches:
            return matches[0]

    raise FileNotFoundError(
        f"Could not find CSV for Beijing station {station!r} under {root_path!r}. "
        f"Expected one of {BEIJING_STATIONS}."
    )


def load_beijing_dataframe(
    root_path=None,
    data_path=None,
    station="Aotizhongxin",
    flag="train",
    seq_len=96,
    pred_len=96,
    features="M",
    target="PM2.5",
    scale=True,
    timeenc=0,
    freq="h",
):
    """
    Load and preprocess one Beijing Multi-Site Air Quality station CSV into (frame, scaler).

    Keeps all 11 numeric pollutant/meteorological columns (dropping non-numeric `wd` and
    metadata columns), fills missing values via linear interpolation + forward/backward fill,
    splits 70% / 10% / 20% (train / val / test) with `seq_len` lookback on val/test,
    standardizes using a StandardScaler fit strictly on the train split, and appends
    `ETT_STAMP_PREFIX` calendar/time stamp columns.
    """
    if flag not in ["train", "val", "test"]:
        raise ValueError(f"Unknown flag {flag!r}; expected 'train', 'val', or 'test'.")
    if features not in ("M", "MS", "S"):
        raise ValueError(f"Unknown features mode {features!r}")

    resolved_root = _resolve_beijing_root_path(root_path)
    csv_path = _resolve_beijing_csv_path(resolved_root, station=station, data_path=data_path)
    df_raw = pd.read_csv(csv_path)

    set_type = {"train": 0, "val": 1, "test": 2}[flag]

    # Build chronological timestamp from year/month/day/hour and sort before splitting.
    dates = pd.to_datetime(df_raw[["year", "month", "day", "hour"]])
    sort_order = dates.argsort(kind="stable")
    df_raw = df_raw.iloc[sort_order].reset_index(drop=True)
    dates = dates.iloc[sort_order].reset_index(drop=True)

    if features in ("M", "MS"):
        if features == "MS" and target not in BEIJING_NUMERIC_COLS:
            raise ValueError(
                f"Unknown target column {target!r} for Beijing dataset. "
                f"Choose from {BEIJING_NUMERIC_COLS}."
            )
        if target in BEIJING_NUMERIC_COLS:
            cols = [c for c in BEIJING_NUMERIC_COLS if c != target] + [target]
        else:
            cols = list(BEIJING_NUMERIC_COLS)
        df_data = df_raw[cols]
    else:
        if target not in BEIJING_NUMERIC_COLS:
            raise ValueError(
                f"Unknown target column {target!r} for Beijing dataset. "
                f"Choose from {BEIJING_NUMERIC_COLS}."
            )
        df_data = df_raw[[target]]

    # Coerce to numeric and impute NAs without dropping rows (preserves hourly cadence).
    df_data = df_data.apply(pd.to_numeric, errors="coerce")
    df_data = df_data.interpolate(method="linear").ffill().bfill()
    if df_data.isna().any().any():
        raise ValueError(f"Beijing CSV {csv_path!r} contains columns that are entirely NA.")

    n_rows = len(df_data)
    num_train = int(n_rows * 0.7)
    num_test = int(n_rows * 0.2)
    num_vali = n_rows - num_train - num_test
    border1s = [0, num_train - seq_len, n_rows - num_test - seq_len]
    border2s = [num_train, num_train + num_vali, n_rows]
    border1, border2 = border1s[set_type], border2s[set_type]

    if border1 < 0 or (border2 - border1) < (seq_len + pred_len):
        raise ValueError(
            f"Insufficient rows ({n_rows}) in {csv_path!r} for split {flag!r} "
            f"with seq_len={seq_len}, pred_len={pred_len}."
        )

    scaler = StandardScaler()
    if scale:
        scaler.fit(df_data.iloc[border1s[0]:border2s[0]].values)
        values = scaler.transform(df_data.values)
    else:
        values = df_data.values

    frame = pd.DataFrame(values[border1:border2], columns=df_data.columns)
    stamp = _build_time_stamp(
        dates.iloc[border1:border2].reset_index(drop=True),
        timeenc=timeenc,
        freq=freq,
        minute_level=False,
    )
    frame = pd.concat([frame, stamp], axis=1)
    return frame, scaler


class Dataset_Beijing(_ETTFromDataFrameMixin, Dataset):
    """Hourly multivariate/univariate Dataset for a Beijing Multi-Site Air Quality station."""

    def __init__(
        self,
        root_path=None,
        flag="train",
        size=None,
        features="M",
        data_path=None,
        station="Aotizhongxin",
        target="PM2.5",
        scale=True,
        timeenc=0,
        freq="h",
        dataframe=None,
        scaler=None,
    ):
        if size is None:
            self.seq_len = 96
            self.label_len = 48
            self.pred_len = 96
        else:
            self.seq_len = size[0]
            self.label_len = size[1]
            self.pred_len = size[2]

        assert flag in ["train", "test", "val"]
        type_map = {"train": 0, "val": 1, "test": 2}
        self.set_type = type_map[flag]

        self.features = features
        self.target = target
        self.scale = scale
        self.timeenc = timeenc
        self.freq = freq

        self.root_path = root_path
        self.data_path = data_path
        self.station = station

        if dataframe is not None:
            self._build_from_dataframe(dataframe, scaler)
        else:
            frame, fitted_scaler = load_beijing_dataframe(
                root_path=root_path,
                data_path=data_path,
                station=station,
                flag=flag,
                seq_len=self.seq_len,
                pred_len=self.pred_len,
                features=features,
                target=target,
                scale=scale,
                timeenc=timeenc,
                freq=freq,
            )
            self._build_from_dataframe(frame, fitted_scaler)

    def __getitem__(self, index):
        s_begin = index
        s_end = s_begin + self.seq_len
        r_begin = s_end - self.label_len
        r_end = r_begin + self.label_len + self.pred_len

        seq_x = self.data_x[s_begin:s_end]
        seq_y = self.data_y[r_begin:r_end]
        seq_x_mark = self.data_stamp[s_begin:s_end]
        seq_y_mark = self.data_stamp[r_begin:r_end]

        return seq_x, seq_y, seq_x_mark, seq_y_mark

    def __len__(self):
        return len(self.data_x) - self.seq_len - self.pred_len + 1

    def inverse_transform(self, data):
        return self.scaler.inverse_transform(data)


def get_beijing_dataset(
    root_path=None,
    station=None,
    data_path=None,
    seq_len=96,
    label_len=48,
    pred_len=96,
    features="M",
    target="PM2.5",
    scale=True,
    timeenc=0,
    freq="h",
):
    """
    Load train, val, and test Dataset_Beijing lists for one station, a list of stations,
    or all 12 Beijing stations (when `station` is None or 'all' and `data_path` is None).
    """
    resolved_root = _resolve_beijing_root_path(root_path)
    size = [seq_len, label_len, pred_len]

    if data_path is not None:
        targets = [(station or os.path.splitext(os.path.basename(data_path))[0], data_path)]
    elif station is None or (isinstance(station, str) and station.lower() == "all"):
        targets = [(s, None) for s in BEIJING_STATIONS]
    elif isinstance(station, str):
        targets = [(station, None)]
    else:
        targets = [(s, None) for s in station]

    train_datasets, val_datasets, test_datasets = [], [], []
    for st, dp in targets:
        common_kwargs = dict(
            root_path=resolved_root,
            size=size,
            features=features,
            data_path=dp,
            station=st,
            target=target,
            scale=scale,
            timeenc=timeenc,
            freq=freq,
        )
        train_datasets.append(Dataset_Beijing(flag="train", **common_kwargs))
        val_datasets.append(Dataset_Beijing(flag="val", **common_kwargs))
        test_datasets.append(Dataset_Beijing(flag="test", **common_kwargs))

    label = "Beijing" if len(targets) > 1 else f"Beijing ({targets[0][0]})"
    print(f"{label} stations loaded:", len(train_datasets))
    print(f"{label} training windows:", sum(len(d) for d in train_datasets))
    print(f"{label} validation windows:", sum(len(d) for d in val_datasets))
    print(f"{label} test windows:", sum(len(d) for d in test_datasets))

    return train_datasets, val_datasets, test_datasets


def get_beijing_client_datasets(
    root_path=None,
    stations=None,
    num_clients=None,
    seq_len=96,
    label_len=48,
    pred_len=96,
    features="M",
    target="PM2.5",
    scale=True,
    timeenc=0,
    freq="h",
    flag="train",
):
    """
    Return per-client Dataset_Beijing objects where each monitoring station is one FL client.
    Defaults to all 12 Beijing stations when `stations` and `num_clients` are omitted.
    """
    resolved_root = _resolve_beijing_root_path(root_path)
    selected_stations = list(BEIJING_STATIONS if stations is None else stations)

    if num_clients is not None:
        if num_clients < 1:
            raise ValueError("num_clients must be >= 1.")
        if num_clients > len(selected_stations):
            raise ValueError(
                f"Requested num_clients={num_clients}, but only {len(selected_stations)} "
                f"stations are available (1 station = 1 client)."
            )
        selected_stations = selected_stations[:num_clients]

    size = [seq_len, label_len, pred_len]
    client_datasets = [
        Dataset_Beijing(
            root_path=resolved_root,
            flag=flag,
            size=size,
            features=features,
            station=station,
            target=target,
            scale=scale,
            timeenc=timeenc,
            freq=freq,
        )
        for station in selected_stations
    ]
    print(
        f"Beijing: {len(client_datasets)} station clients "
        f"-> {len(client_datasets[0])} windows per client ({flag})"
    )
    return client_datasets

class TimeSeriesDataSet(Dataset):
    """
    TimeSeriesDataSet is a dataset that takes a pandas Series and converts it into a dataset that can be used for training a time series model.
    """

    def __init__(
        self,
        series: Series,
        offset=datetime.timedelta(days=1),
        observation_length=datetime.timedelta(days=13),
        target_length=datetime.timedelta(days=1),
        step_size=datetime.timedelta(minutes=15),
        verbose=False,
        normalize="no",
    ):
        self.fig_size = (15, 3.5)
        self.sample_frequency = series.index[1] - series.index[0]
        self.freq_in_day = int((60 * 60 * 24) / self.sample_frequency.total_seconds())
        self.series = adjust_for_daylight_saving(series, freq=self.sample_frequency)
        self.name = self.series.name
        self.step_size = step_size
        self.obs_length = observation_length
        self.tar_length = target_length

        # Remove the first day because we want to predict the next day at midnight
        next_day_date = (self.series.index[0] + offset).replace(hour=0, minute=0, second=0, microsecond=0)
        if verbose:
            print("First date:", self.series.index[0], "Next day date:", next_day_date)
        self.series = self.series[self.series.index >= next_day_date]

        ## Transform series ##
        if isinstance(normalize, str):
            if normalize == "minmax":
                # Min max the series to 0 and 1
                self.original_min, self.original_max = self.series.min(), self.series.max()
                self.normalize = ("minmax", self.original_min, self.original_max)
                self.series = (self.series - self.original_min) / (self.original_max - self.original_min)
            elif normalize == "standard":
                # Standardize the series
                self.original_mean, self.original_std = self.series.mean(), self.series.std()
                self.normalize = ("standard", self.original_mean, self.original_std)
                self.series = (self.series - self.original_mean) / self.original_std
            elif normalize == "no":
                self.normalize = ("no", 0, 1)
        elif isinstance(normalize, tuple):
            if normalize[0] == "minmax":
                self.normalize, self.original_min, self.original_max = normalize, normalize[1], normalize[2]
                self.series = (self.series - self.original_min) / (self.original_max - self.original_min)
            elif normalize[0] == "standard":
                self.normalize, self.original_mean, self.original_std = normalize, normalize[1], normalize[2]
                self.series = (self.series - self.original_mean) / self.original_std
            elif normalize[0] == "no":
                self.normalize = normalize

        # Determine the number of values inside the observation and target sequences
        if verbose:
            print("Sample frequency:", self.sample_frequency)
        self.n_obs = int(self.obs_length / self.sample_frequency)
        self.n_targets = int(self.tar_length / self.sample_frequency)
        if verbose:
            print("n_obs:", self.n_obs, "n_targets:", self.n_targets)

        # Determin the date range according to the step size, these become the indexes of the dataset
        self.start_date = self.series.index[0] + self.obs_length  # Start one week in
        self.end_date = self.series.index[-1] - self.tar_length  # End one day before the end
        date_range = pd.date_range(start=self.start_date, end=self.end_date, freq=self.step_size)
        if verbose:
            print(
                "Date range:",
                date_range[0],
                "to",
                date_range[-1],
                "with step size",
                self.step_size,
                "equal to",
                len(date_range),
                "samples",
            )

        # Create the X and Y tensors
        self.n_features = 6
        self.X = []
        self.Y = []
        if verbose:
            print("X:", self.X.shape, "Y:", self.Y.shape)

        # Fill the X and Y tensors with rolling window
        for i, date in enumerate(date_range):
            observation = self.series.loc[date - self.obs_length : date - self.sample_frequency]
            target = self.series.loc[date : date + self.tar_length - self.sample_frequency]

            if observation.sum() == 0 or target.sum() == 0:
                # print('Skipping', date, 'because of missing data!')
                continue

            if len(observation) != self.n_obs or len(target) != self.n_targets:
                if verbose:
                    print(
                        "Skipping",
                        date,
                        "because of wrong length: ",
                        len(observation),
                        len(target),
                        "instead of",
                        self.n_obs,
                        self.n_targets,
                        "!",
                    )
                continue

            def get_time_encodings(df_datetime_index):
                hour_of_day = df_datetime_index.hour.values / 24
                day_of_week = df_datetime_index.dayofweek.values / 7
                month_of_year = df_datetime_index.month.values / 12
                day_of_month = df_datetime_index.day.values / 31
                day_of_year = df_datetime_index.dayofyear.values / 365
                return hour_of_day, day_of_week, month_of_year, day_of_month, day_of_year

            y_values = np.stack((target.values, *get_time_encodings(target.index)), axis=1)
            self.Y.append(torch.tensor(y_values).float())

            x_values = np.stack((observation.values, *get_time_encodings(observation.index)), axis=1)
            self.X.append(torch.tensor(x_values).float())

        self.X = torch.stack(self.X)
        self.Y = torch.stack(self.Y)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.Y[idx]

    def it(self, tensor):
        if self.normalize[0] == "minmax":
            return tensor * (self.original_max - self.original_min) + self.original_min
        elif self.normalize[0] == "standard":
            return tensor * self.original_std + self.original_mean
        elif self.normalize[0] == "no":
            return tensor

    def plot_series(self, start_date=None, duration=None, input_feature="kW", save_fig=None):
        if start_date is None:
            start_date = self.start_date
        if duration is None:
            duration = self.end_date - self.start_date

        self.series.index = self.series.index.map(lambda x: pd.Timestamp(x).floor("min"))

        fig, ax = plt.subplots(figsize=self.fig_size)
        self.series[start_date : start_date + duration].plot(ax=ax, label=f"{input_feature}")
        ax.set_title(f'Column "{self.name}" from {start_date.strftime("%d-%m-%Y")} to {(start_date + duration).strftime("%d-%m-%Y")} ({duration.days} days)')
        ax.set_xlabel("Time")

        plt.legend()
        plt.tight_layout()
        if save_fig is not None:
            plt.savefig(save_fig, bbox_inches="tight")
        plt.show()

    def plot(self, idx, features=[0, 1, 2, 3, 4, 5], input_feature="Input", it=False, save_fig=None):
        """
        Plot the idx'th sample
        """
        x, y = self[idx]
        xaxis = pd.date_range(start=self.start_date + (idx * self.step_size), periods=x.shape[0] + y.shape[0], freq=self.sample_frequency)
        fig, ax = plt.subplots(figsize=self.fig_size)
        ax.set_xlabel("Time")
        ax.set_title(f'Column "{self.name}" sample {idx}: Observation vs. Prediction Target')
        input_lines = []
        if it:
            x[:, 0] = self.it(x[:, 0])
            y[:, 0] = self.it(y[:, 0])

        if 0 in features:
            (line1_1,) = ax.plot(xaxis[: x.shape[0]], x[:, 0], label=f"Observation {input_feature}")
            input_lines.append(line1_1)
        if 1 in features:
            (line1_2,) = ax.plot(xaxis[: x.shape[0]], x[:, 1], label="Observation Hour")
            input_lines.append(line1_2)
        if 2 in features:
            (line1_3,) = ax.plot(xaxis[: x.shape[0]], x[:, 2], label="Observation Weekday")
            input_lines.append(line1_3)
        if 3 in features:
            (line1_4,) = ax.plot(xaxis[: x.shape[0]], x[:, 3], label="Observation Month")
            input_lines.append(line1_4)
        if 4 in features:
            (line1_5,) = ax.plot(xaxis[: x.shape[0]], x[:, 4], label="Observation Day")
            input_lines.append(line1_5)
        if 5 in features:
            (line1_6,) = ax.plot(xaxis[: x.shape[0]], x[:, 5], label="Observation Yearday")
            input_lines.append(line1_6)

        (line2,) = ax.plot(xaxis[x.shape[0] :], y[:, 0], label=f"Target {input_feature}")

        def format_tick(tick):
            date = datetime.datetime(1970, 1, 1) + datetime.timedelta(days=tick)
            day_name = date.strftime("%a")
            return date.strftime("%d-%m-%Y") + "(" + day_name + ")"

        ax.xaxis.set_major_formatter(FuncFormatter(lambda tick, _: format_tick(tick)))
        ax.legend()
        plt.tight_layout()
        if save_fig is not None:
            plt.savefig(save_fig, bbox_inches="tight")

        return xaxis, fig, ax, tuple(input_lines), line2


class ElectricityDataSet(TimeSeriesDataSet):
    """
    Electricity datasets are different because they only want to predict the coming 24 hours at midnight given the previous week.

    - Notes:
        Predictions are to be made at midnight for the coming day, so the dataset is offset by one day.
        The datasets have daylight savings so the dataset deals with this by interpolating the missing values and averaging the dupicated values.
        The plot function plots the idx'th sample of the dataset.
        The plot_weekly_average function plots the average of the dataset over a weeks time. important to set observation length and target length to a total of 7 days.
    """

    def __init__(
        self,
        series: Series,
        offset=datetime.timedelta(days=1),
        observation_length=datetime.timedelta(days=13),
        target_length=datetime.timedelta(days=1),
        step_size=datetime.timedelta(minutes=15),
        verbose=False,
        normalize="no",
    ):
        super().__init__(
            series,
            offset=offset,
            observation_length=observation_length,
            target_length=target_length,
            step_size=step_size,
            verbose=verbose,
            normalize=normalize,
        )

    def plot(self, idx, features=[0, 1, 2, 3, 4, 5], it=False, save_fig=None):
        return super().plot(idx, features, input_feature="kW", it=it, save_fig=save_fig)

    def plot_weekly_load_profile(
        self,
        plot_individual=True,
        median_instead_of_average=False,
        model=None,
        device="cpu",
        verbose=False,
        it=False,
        save_fig=None,
    ):
        """
        Plot the average of the dataset over a weeks time. This allows to see the weekly pattern of the dataset.
        In case of electricity, it the week day influences the electricity consumption.
        For example, on a Sunday, the electricity consumption is higher than on a Monday.
        Week days are: Monday=0, Tuesday=1, Wednesday=2, Thursday=3, Friday=4, Saturday=5, Sunday=6
        """
        fig, ax = plt.subplots(figsize=self.fig_size)
        freq_in_day = self.freq_in_day

        xaxis = np.linspace(0, 7, freq_in_day * 7)  # Week in 15 minute intervals
        week_colors = ["red", "orange", "black", "green", "blue", "purple", "turquoise"]
        days = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
        for day in range(7):
            day_mask = (self.Y[:, :, day_of_week_index := 2] * 7 == day).all(dim=1)  # Day of the week is index 2
            Y_day = self.Y[day_mask][:, :, 0].T
            if model is not None:
                model.eval()
                X_day = self.X[day_mask]
                with torch.no_grad():
                    Y_hat = model(X_day[:, :, model.features].to(device)).detach().cpu()
                if it:
                    Y_hat = self.it(Y_hat)
                    Y_day = self.it(Y_day)

                ax.plot(
                    xaxis[freq_in_day * day : freq_in_day * (day + 1)],
                    Y_hat.numpy().T,
                    color=week_colors[day],
                    alpha=0.2,
                    linewidth=0.5,
                )
                ax.plot(
                    xaxis[freq_in_day * day : freq_in_day * (day + 1)],
                    Y_hat.numpy().T.mean(axis=1),
                    color=week_colors[day],
                    linestyle="--",
                )
                if median_instead_of_average:
                    ax.plot(
                        xaxis[freq_in_day * day : freq_in_day * (day + 1)],
                        Y_day.median(axis=1)[0],
                        color="brown",
                        linestyle="-.",
                        linewidth=0.8,
                    )
                else:
                    ax.plot(
                        xaxis[freq_in_day * day : freq_in_day * (day + 1)],
                        Y_day.mean(dim=1),
                        color="brown",
                        linestyle="-.",
                        linewidth=0.8,
                    )
                model.train()
                del X_day, Y_hat, Y_day
            else:
                if it:
                    Y_day = self.it(Y_day)

                if plot_individual:
                    ax.plot(xaxis[freq_in_day * day : freq_in_day * (day + 1)], Y_day.numpy(), color=week_colors[day], alpha=0.01)
                if median_instead_of_average:
                    ax.plot(xaxis[freq_in_day * day : freq_in_day * (day + 1)], Y_day.median(dim=1)[0], color=week_colors[day])
                else:
                    ax.plot(xaxis[freq_in_day * day : freq_in_day * (day + 1)], Y_day.mean(dim=1), color=week_colors[day])

        ax.xaxis.set_major_formatter(FuncFormatter(lambda tick, _: days[int(tick) % len(days)]))
        ax.set_xlabel("Day of the Week")
        ax.set_ylabel("Electricity kW")
        aggregation_type = "Median" if median_instead_of_average else "Average"
        legend_elements = [Line2D([0], [0], color=week_colors[day], lw=4, label=f"{days[day]}") for day in range(7)]
        if model is not None:
            legend_elements.append(Line2D([0], [0], color="brown", lw=2, linestyle="-.", label=f"Dataset {aggregation_type}"))

        ax.legend(handles=legend_elements)
        title = f'Consumer "{self.name}": {aggregation_type} Weekday Electricity Consumption Over {self.end_date - self.start_date} Days'
        if model is not None:
            title += f" with {model.name}"
        ax.set_title(title)
        plt.tight_layout()
        if save_fig is not None:
            plt.savefig(save_fig, bbox_inches="tight")

        if verbose:
            plt.show()
        else:
            plt.close(fig)
        return fig, ax


def adjust_for_daylight_saving(df_before, method="time", freq="15min"):
    """
    Adjusts a DataFrame for daylight saving time (DST) changes by interpolating missing values and averaging duplicate values.

    This function creates a continuous time series without gaps or overlaps caused by DST transitions. Missing values
    at the start of DST are interpolated using the specified method, while duplicated values at the end of DST are
    averaged.

    Parameters:
    df_before (pd.DataFrame): DataFrame with a datetime index that may contain gaps or duplicates due to DST.
    method (str, optional): Interpolation method for filling missing values. Default is 'time'.
    freq (str, optional): Frequency of the expected time series in the DataFrame. Default is '15min'.

    Returns:
    pd.DataFrame: Adjusted DataFrame with continuous and consistent time indexing across DST changes.
    """
    date_range = pd.date_range(start=df_before.index.min(), end=df_before.index.max(), freq=freq)
    daylight_saving_begin = date_range.difference(df_before.index)
    df_after = df_before.copy()
    for i in range(len(daylight_saving_begin)):
        df_after.loc[daylight_saving_begin[i]] = None
    df_after.interpolate(method=method, inplace=True)
    df_after = df_after.groupby(df_after.index).mean()
    return df_after


def time_series_train_test_split(series, test_size=0.2) -> tuple[Series, Series]:
    """
    Splits the time series data into train and test sets.

    Parameters:
    series (pandas.Series or pandas.DataFrame): The time series data.
    test_size (float): The proportion of the dataset to include in the test split (0 to 1).

    Returns:
    train, test (tuple): Tuple containing the training set and the test set.
    """
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1")

    split_idx = int(len(series) * (1 - test_size))
    train = series.iloc[:split_idx]
    test = series.iloc[split_idx:]

    return train, test


def get_datasets(
    dataset,
    normalize,
    columns,
    train_stride,
    observation_days,
    future_days,
    validation_stride=24,
    split_ratio=0.2,
    should_dropna=True,
    drop_leading_zeros=True,
    smaller=False,
) -> tuple[list[TimeSeriesDataSet], list[TimeSeriesDataSet], list[TimeSeriesDataSet]]:
    df, dataset_class = get_dataset_df(dataset)

    train_sets, val_sets, test_sets = [], [], []
    if isinstance(columns, str):
        columns = [columns]
    if isinstance(columns, int):
        columns = [df.columns[columns]]
    if isinstance(columns, list) and isinstance(columns[0], int):
        columns = df.columns[columns]

    for column in columns:
        data_series = df.loc[:, column]

        if should_dropna:
            data_series = data_series.dropna()

        if drop_leading_zeros:
            first_non_zero_index = data_series.ne(0).idxmax()
            data_series = data_series.loc[first_non_zero_index:]

        if smaller:
            print("Smaller dataset (hardcoded in datahandler class for quick testing)")
            _, data_series = time_series_train_test_split(data_series, test_size=0.2)

        train_series, test_series = time_series_train_test_split(data_series, test_size=split_ratio)
        train_series, val_series = time_series_train_test_split(train_series, test_size=split_ratio)

        train_sets.append(
            train_set := dataset_class(
                train_series,
                step_size=datetime.timedelta(hours=train_stride),
                observation_length=datetime.timedelta(days=observation_days),
                target_length=datetime.timedelta(days=future_days),
                normalize=normalize,
            )
        )

        test_sets.append(
            dataset_class(
                test_series,
                step_size=datetime.timedelta(hours=validation_stride),
                observation_length=datetime.timedelta(days=observation_days),
                target_length=datetime.timedelta(days=future_days),
                normalize=normalize,
            )
        )

        val_sets.append(
            dataset_class(
                val_series,
                step_size=datetime.timedelta(hours=validation_stride),
                observation_length=datetime.timedelta(days=observation_days),
                target_length=datetime.timedelta(days=future_days),
                normalize=normalize,
            )
        )
    return train_sets, val_sets, test_sets


class ConcatSliceDataset(ConcatDataset):
    def __init__(self, datasets):
        super().__init__(datasets)

    def __getitem__(self, idx):
        if isinstance(idx, slice):
            min_idx = idx.start if idx.start is not None else 0
            max_idx = idx.stop if idx.stop is not None else len(self)
            step = idx.step if idx.step is not None else 1

            # print('min_idx:', min_idx, 'max_idx:', max_idx, 'step:', step)

            datasets_to_stack = []
            for cum, dataset in zip(self.cumulative_sizes, self.datasets):
                # print('Cum:', cum, 'Dataset length:', len(dataset))

                if min_idx < cum and max_idx <= cum:
                    # print('Slice is completely in dataset')
                    datasets_to_stack.append(dataset[min_idx:max_idx:step])
                elif min_idx < cum and max_idx > cum:
                    # print('Slice starts in this dataset but ends further on')
                    datasets_to_stack.append(dataset[min_idx::step])
                elif min_idx > cum:
                    # print('Slice starts further on')
                    min_idx = max(min_idx - cum, 0)
                    max_idx = max(max_idx - cum, 0)
                    continue
            # datasets_to_stack contains tuples of X and Y tensors these should be stacked such that 2 new tensors are created
            # one for X and one for Y
            # print('Datasets to stack:', len(datasets_to_stack))

            X, Y = zip(*datasets_to_stack)
            del datasets_to_stack
            return torch.cat(X), torch.cat(Y)

        return super().__getitem__(idx)


# tsf file loading data_loader.py


# Converts the contents in a .tsf file into a dataframe and returns it along with other meta-data of the dataset: frequency, horizon, whether the dataset contains missing values and whether the series have equal lengths
#
# Parameters
# full_file_path_and_name - complete .tsf file path
# replace_missing_vals_with - a term to indicate the missing values in series in the returning dataframe
# value_column_name - Any name that is preferred to have as the name of the column containing series values in the returning dataframe
def convert_tsf_to_dataframe(
    full_file_path_and_name,
    replace_missing_vals_with="NaN",
    value_column_name="series_value",
):
    col_names = []
    col_types = []
    all_data = {}
    line_count = 0
    frequency = None
    forecast_horizon = None
    contain_missing_values = None
    contain_equal_length = None
    found_data_tag = False
    found_data_section = False
    started_reading_data_section = False

    with open(full_file_path_and_name, "r", encoding="cp1252") as file:
        for line in file:
            # Strip white space from start/end of line
            line = line.strip()

            if line:
                if line.startswith("@"):  # Read meta-data
                    if not line.startswith("@data"):
                        line_content = line.split(" ")
                        if line.startswith("@attribute"):
                            if len(line_content) != 3:  # Attributes have both name and type
                                raise Exception("Invalid meta-data specification.")

                            col_names.append(line_content[1])
                            col_types.append(line_content[2])
                        else:
                            if len(line_content) != 2:  # Other meta-data have only values
                                raise Exception("Invalid meta-data specification.")

                            if line.startswith("@frequency"):
                                frequency = line_content[1]
                            elif line.startswith("@horizon"):
                                forecast_horizon = int(line_content[1])
                            elif line.startswith("@missing"):
                                contain_missing_values = bool(strtobool(line_content[1]))
                            elif line.startswith("@equallength"):
                                contain_equal_length = bool(strtobool(line_content[1]))

                    else:
                        if len(col_names) == 0:
                            raise Exception("Missing attribute section. Attribute section must come before data.")

                        found_data_tag = True
                elif not line.startswith("#"):
                    if len(col_names) == 0:
                        raise Exception("Missing attribute section. Attribute section must come before data.")
                    elif not found_data_tag:
                        raise Exception("Missing @data tag.")
                    else:
                        if not started_reading_data_section:
                            started_reading_data_section = True
                            found_data_section = True
                            all_series = []

                            for col in col_names:
                                all_data[col] = []

                        full_info = line.split(":")

                        if len(full_info) != (len(col_names) + 1):
                            raise Exception("Missing attributes/values in series.")

                        series = full_info[len(full_info) - 1]
                        series = series.split(",")

                        if len(series) == 0:
                            raise Exception(
                                "A given series should contains a set of comma separated numeric values. At least one numeric value should be there in a series. Missing values should be indicated with ? symbol"
                            )

                        numeric_series = []

                        for val in series:
                            if val == "?":
                                numeric_series.append(replace_missing_vals_with)
                            else:
                                numeric_series.append(float(val))

                        if numeric_series.count(replace_missing_vals_with) == len(numeric_series):
                            raise Exception(
                                "All series values are missing. A given series should contains a set of comma separated numeric values. At least one numeric value should be there in a series."
                            )

                        all_series.append(pd.Series(numeric_series).array)

                        for i in range(len(col_names)):
                            att_val = None
                            if col_types[i] == "numeric":
                                att_val = int(full_info[i])
                            elif col_types[i] == "string":
                                att_val = str(full_info[i])
                            elif col_types[i] == "date":
                                att_val = datetime.datetime.strptime(full_info[i], "%Y-%m-%d %H-%M-%S")
                            else:
                                raise Exception(
                                    "Invalid attribute type."
                                )  # Currently, the code supports only numeric, string and date types. Extend this as required.

                            if att_val is None:
                                raise Exception("Invalid attribute value.")
                            else:
                                all_data[col_names[i]].append(att_val)

                line_count = line_count + 1

        if line_count == 0:
            raise Exception("Empty file.")
        if len(col_names) == 0:
            raise Exception("Missing attribute section.")
        if not found_data_section:
            raise Exception("Missing series information under data section.")

        all_data[value_column_name] = all_series
        loaded_data = pd.DataFrame(all_data)

        return (loaded_data, frequency, forecast_horizon, contain_missing_values, contain_equal_length)


# Used for Flower Framework Client factory
def get_dataset_df(dataset):
    def try_read_csv_in_paths(file_path, root_paths=["./", "./data", "../data", "../../data"]):
        project = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        roots = [os.getenv("TS_DATA_DIR") or os.path.join(project, "data"), *root_paths,
                 os.path.join(project, "data_archive")]
        for root_path in roots:
            try:
                return pd.read_csv(
                    root_path + file_path,
                    index_col="Time",
                    parse_dates=["Time"],
                )
            except FileNotFoundError:
                pass
        raise FileNotFoundError(f"Missing legacy dataset {file_path}. See data/README.md.")

    dataset_class = TimeSeriesDataSet
    if dataset == "london_smartmeter":
        dataset_class = ElectricityDataSet
        df = try_read_csv_in_paths("/LondonSmartMeter/london_smart_meters_dataset_without_missing_values_first_30_consumers.csv")

    elif dataset == "electricity_321":
        dataset_class = ElectricityDataSet
        df = try_read_csv_in_paths("/Electricity321Hourly/electricity_hourly_dataset.csv")
    elif dataset == "electricity_370":
        dataset_class = ElectricityDataSet
        df = try_read_csv_in_paths("/Electricity370/LD2011_2014_first_40_consumers.csv")
    elif dataset == "kddcup":
        df = try_read_csv_in_paths("/KDDCup_2018/kdd_cup_2018_dataset_without_missing_values.csv")
    return df, dataset_class


def get_datasets_from_df(
    df,
    dataset_class,
    columns,
    normalize,
    train_stride,
    observation_days,
    future_days,
    validation_stride=24,
    split_ratio=0.2,
    should_dropna=True,
) -> tuple[list[TimeSeriesDataSet], list[TimeSeriesDataSet], list[TimeSeriesDataSet]]:
    train_sets, val_sets, test_sets = [], [], []
    if isinstance(columns, str):
        columns = [columns]
    if isinstance(columns, int):
        columns = [df.columns[columns]]
    if isinstance(columns, list) and isinstance(columns[0], int):
        columns = df.columns[columns]

    for consumer in columns:
        data_series = df.loc[:, consumer].dropna() if should_dropna else df.loc[:, consumer]

        train_series, test_series = time_series_train_test_split(data_series, test_size=split_ratio)
        train_series, val_series = time_series_train_test_split(train_series, test_size=split_ratio)

        train_sets.append(
            train_set := dataset_class(
                train_series,
                step_size=datetime.timedelta(hours=train_stride),
                observation_length=datetime.timedelta(days=observation_days),
                target_length=datetime.timedelta(days=future_days),
                normalize=normalize,
            )
        )

        test_sets.append(
            dataset_class(
                test_series,
                step_size=datetime.timedelta(hours=validation_stride),
                observation_length=datetime.timedelta(days=observation_days),
                target_length=datetime.timedelta(days=future_days),
                normalize=train_set.normalize,
            )
        )

        val_sets.append(
            dataset_class(
                val_series,
                step_size=datetime.timedelta(hours=validation_stride),
                observation_length=datetime.timedelta(days=observation_days),
                target_length=datetime.timedelta(days=future_days),
                normalize=train_set.normalize,
            )
        )
    return train_sets, val_sets, test_sets


def get_mean_std_dataloader(
    data_loader,
    device="cpu",
    target_length=None,
):
    """Calculate per-channel statistics over batch and time dimensions."""
    if target_length is not None:
        input_count, target_count = 0, 0

        if target_length is not None and target_length <= 0:
            raise ValueError("target_length must be positive.")

        inputs_sum, inputs_sum_sq = 0.0, 0.0
        targets_sum, targets_sum_sq = 0.0, 0.0

        for batch in data_loader:
            inputs, targets = batch[0], batch[1]

            if target_length is not None:
                if targets.ndim != 3 or targets.shape[1] < target_length:
                    raise ValueError(
                        "Expected targets shaped [batch, time, features] "
                        "with enough steps for target_length."
                    )
                targets = targets[:, -target_length:, :]

            inputs = inputs.reshape(-1, inputs.size(-1)).double()
            targets = targets.reshape(-1, targets.size(-1)).double()

            inputs_sum += inputs.sum(dim=0)
            inputs_sum_sq += inputs.square().sum(dim=0)
            input_count += inputs.shape[0]

            targets_sum += targets.sum(dim=0)
            targets_sum_sq += targets.square().sum(dim=0)
            target_count += targets.shape[0]

        if input_count == 0 or target_count == 0:
            raise ValueError("Cannot calculate statistics from an empty loader.")

        inputs_mean = inputs_sum / input_count
        targets_mean = targets_sum / target_count

        inputs_std = (
            inputs_sum_sq / input_count - inputs_mean.square()
        ).clamp_min(0).sqrt()

        targets_std = (
            targets_sum_sq / target_count - targets_mean.square()
        ).clamp_min(0).sqrt()

        return tuple(
            value.to(device=device, dtype=torch.float32)
            for value in (
                inputs_mean,
                inputs_std,
                targets_mean,
                targets_std,
            )
        )
    
def get_mean_std_dataloader(
    data_loader,
    device="cpu",
    target_length=None,
):
    """Calculate per-channel statistics over batch and time dimensions."""
    if target_length is not None:
        input_count, target_count = 0, 0

        if target_length is not None and target_length <= 0:
            raise ValueError("target_length must be positive.")

        inputs_sum, inputs_sum_sq = 0.0, 0.0
        targets_sum, targets_sum_sq = 0.0, 0.0

        for batch in data_loader:
            inputs, targets = batch[0], batch[1]

            if target_length is not None:
                if targets.ndim != 3 or targets.shape[1] < target_length:
                    raise ValueError(
                        "Expected targets shaped [batch, time, features] "
                        "with enough steps for target_length."
                    )
                targets = targets[:, -target_length:, :]

            inputs = inputs.reshape(-1, inputs.size(-1)).double()
            targets = targets.reshape(-1, targets.size(-1)).double()

            inputs_sum += inputs.sum(dim=0)
            inputs_sum_sq += inputs.square().sum(dim=0)
            input_count += inputs.shape[0]

            targets_sum += targets.sum(dim=0)
            targets_sum_sq += targets.square().sum(dim=0)
            target_count += targets.shape[0]

        if input_count == 0 or target_count == 0:
            raise ValueError("Cannot calculate statistics from an empty loader.")

        inputs_mean = inputs_sum / input_count
        targets_mean = targets_sum / target_count

        inputs_std = (
            inputs_sum_sq / input_count - inputs_mean.square()
        ).clamp_min(0).sqrt()

        targets_std = (
            targets_sum_sq / target_count - targets_mean.square()
        ).clamp_min(0).sqrt()

        return tuple(
            value.to(device=device, dtype=torch.float32)
            for value in (
                inputs_mean,
                inputs_std,
                targets_mean,
                targets_std,
            )
        )
    
    inputs_sum_, inputs_sum_sq = 0.0, 0.0
    targets_sum_, targets_sum_sq = 0.0, 0.0
    total_samples = 0

    for batch in data_loader:
        inputs, targets = batch[0], batch[1]
        inputs = inputs.view(-1, inputs.size(-1))
        targets = targets.view(-1, targets.size(-1))

        inputs_sum_ += inputs.sum(dim=0)
        inputs_sum_sq += (inputs**2).sum(dim=0)
        targets_sum_ += targets.sum(dim=0)
        targets_sum_sq += (targets**2).sum(dim=0)
        total_samples += inputs.size(0)

    inputs_mean = inputs_sum_ / total_samples
    inputs_std = (
        inputs_sum_sq / total_samples - inputs_mean**2
    ) ** 0.5

    targets_mean = targets_sum_ / total_samples
    targets_std = (
        targets_sum_sq / total_samples - targets_mean**2
    ) ** 0.5

    return (
        inputs_mean.to(device),
        inputs_std.to(device),
        targets_mean.to(device),
        targets_std.to(device),
    )
