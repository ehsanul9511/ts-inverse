# Data for the current experiments

A normal clone includes four ETT files and twelve Beijing station files, about 57.6 MB total. No conversion is necessary. The expected paths relative to this directory are

```text
ETT-small/{ETTh1,ETTh2,ETTm1,ETTm2}.csv
BeijingMultiSiteAirQuality/PRSA_Data_20130301-20170228/PRSA_Data_<station>_20130301-20170228.csv
```

[SHA256SUMS](SHA256SUMS) lists the exact filenames and original byte hashes. Run `sha256sum -c SHA256SUMS` from this directory or use the setup check from the root. To keep the inputs elsewhere, point `TS_DATA_DIR` or `--data-dir` at the parent of both directories. Preserve line endings.

## ETT

Credit Haoyi Zhou and the [ETDataset contributors](https://github.com/zhouhaoyi/ETDataset), Electricity Transformer Dataset, associated with [Informer](https://arxiv.org/abs/2012.07436). The four CSVs are redistributed unchanged under the [upstream CC BY-ND 4.0 license](https://github.com/zhouhaoyi/ETDataset/blob/main/LICENSE). To restore a missing file, download its raw version from [ETT-small](https://github.com/zhouhaoyi/ETDataset/tree/main/ETT-small) and keep its original filename. For example, from the project root

```bash
mkdir -p data/ETT-small
curl -fL https://raw.githubusercontent.com/zhouhaoyi/ETDataset/main/ETT-small/ETTh1.csv -o data/ETT-small/ETTh1.csv
```

ETTh is hourly and ETTm is sampled every 15 minutes. Columns after date are HUFL, HULL, MUFL, MULL, LUFL, LULL and OT. The runner uses HUFL for the property and OT as the designated forecasting target, with multivariate forecasting. The loader uses chronological 12/4/4 blocks of 30 days, with preceding history available for validation and test windows. Standardization uses training statistics.

## Beijing

Credit Chen, S. (2017), [Beijing Multi-Site Air Quality](https://doi.org/10.24432/C5RK5G), UCI Machine Learning Repository, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The station CSVs are unchanged from the downloaded archive. To restore them, use the [UCI download](https://archive.ics.uci.edu/dataset/501/beijing+multi+site+air+quality+data), extract the outer archive, then extract `PRSA2017_Data_20130301-20170228.zip` under `data/BeijingMultiSiteAirQuality/`. Keep the station subdirectory shown above. Verify against the manifest.

The experiment uses one client per station. PM2.5 is the default property and target. The other numeric channels are PM10, SO2, NO2, CO, O3, TEMP, PRES, DEWP, RAIN and WSPM. The [loader](../src/ts_inverse/datahandler.py) handles missing values and chronological splits of approximately 70% training, 10% validation and 20% testing. The federated worker standardizes with pooled training rows across stations. Do not standardize the CSVs manually.

## Legacy files

The original download and preprocessing notebooks are for historical experiments. The migration moved older datasets, archive files and miscellaneous Beijing files to the ignored `data_archive/` directory, preserving paths relative to `data/`. Git does not transfer this directory. Copy it separately for legacy experiments. The legacy CSV loader searches the archive as a fallback. To restore a dataset, move its directory back under `data/` after checking that the destination does not already exist. The optional `_evaluation` checkpoints and generated auxiliary caches are local only.

## Historical dataset notes

# Electricity 321 Hourly
## Source:
[https://zenodo.org/records/4656140 (Electricity 321 Hourly)](https://zenodo.org/records/4656140) at Zenodo.
## Description: 
The electricity dataset represents the electricity consumption of 370 clients recorded in 15-minutes periods in Kilowatt (kW) from 2011 to 2014.
The uploaded dataset is an aggregated version of the original dataset used by Lai et al. (2017). It contains 321 hourly time series from 2012 to 2014.

# Electricity370
## Source:
[https://archive.ics.uci.edu/dataset/321/electricityloaddiagrams20112014 (Electricity 370)](https://archive.ics.uci.edu/dataset/321/electricityloaddiagrams20112014) at UCI.

## Description:
Data set has no missing values.
Values are in kW of each 15 min. To convert values in kWh values must be divided by 4.
Each column represent one client. Some clients were created after 2011. In these cases consumption were considered zero.
All time labels report to Portuguese hour. However all days present 96 measures (24*4). Every year in March time change day (which has only 23 hours) the values between 1:00 am and 2:00 am are zero for all points. Every year in October time change day (which has 25 hours) the values between 1:00 am and 2:00 am aggregate the consumption of two hours.

Data set were saved as txt using csv format, using semi colon (;).
First column present date and time as a string with the following format 'yyyy-mm-dd hh:mm:ss'
Other columns present float values with consumption in kW

## Processing:
1. Replaced all comma's with dots.
2. Replaced all semi-colons with commas.

# KDDCup_2018
## Source:
[https://zenodo.org/records/4656756 (KDD Cup 2018)](https://zenodo.org/records/4656756) at Zenodo.

## Description:
This dataset was used in the KDD Cup 2018 forecasting competition. It contains long hourly time series representing the air quality levels in 59 stations in 2 cities: Beijing (35 stations) and London (24 stations) from 01/01/2017 to 31/03/2018. The air quality level is represented in multiple measurements such as PM2.5, PM10, NO2, CO, O3 and SO2.

The dataset uploaded here contains 270 hourly time series which have been categorized using city, station name and air quality measurement. 

The original dataset contains missing values. The leading missing values of a given series were replaced by zeros and the remaining missing values were replaced by carrying forward the corresponding last observations (LOCF method). 

# LondonSmartMeter

## Source:
[https://zenodo.org/records/4656091 (London Smart Meter)](https://zenodo.org/records/4656091) at Zenodo.

## Description:
Kaggle London Smart Meters dataset contains 5560 half hourly time series that represent the energy consumption readings of London households in kilowatt hour (kWh) from November 2011 to February 2014.

The original dataset contains missing values. They have been replaced by carrying forward the corresponding last observations (LOCF method).
