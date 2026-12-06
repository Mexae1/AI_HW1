import numpy as np
import pandas as pd

TARGET = 'selling_price'
NUM = ['year', 'km_driven', 'mileage', 'engine', 'max_power', 'torque', 'max_torque_rpm', 'seats']
CAT = ['name', 'fuel', 'seller_type', 'transmission', 'owner', 'seats']
RAW = [column for column in NUM if column != 'max_torque_rpm'] + CAT[:-1]
SOURCE = 'https://raw.githubusercontent.com/Murcha1990/MLDS_ML_2022/main/Hometasks/HT1/'


def parse(frame):
    result = frame.copy()
    number = r'(\d+(?:\.\d+)?)'
    for col in ['mileage', 'engine', 'max_power']:
        result[col] = result[col].astype('string').str.extract(number)[0].astype(float)
    mileage_cng = frame.mileage.astype('string').str.contains('km/kg', case=False, na=False)
    result.loc[mileage_cng, 'mileage'] = np.nan
    raw_torque = frame.torque.astype('string').str.lower().str.replace(',', '', regex=False)
    result['torque'] = raw_torque.str.extract(number)[0].astype(float)
    kgm = raw_torque.str.contains(r'kg\s*m', na=False)
    result.loc[kgm, 'torque'] *= 9.80665
    rpm = raw_torque.str.replace(r'^\s*\d+(?:\.\d+)?', '', regex=True)
    rpm = rpm.str.extractall(r'(\d{3,5}(?:\.\d+)?)')[0].astype(float)
    result['max_torque_rpm'] = rpm.groupby(level=0).max()
    return result


def categories(frame, engineered=False):
    result = frame.copy()
    words = result.name.str.split()
    result['name'] = words.str[0]
    if engineered:
        result['model_name'] = words.str[:2].str.join(' ')
        result['age_squared'] = (2020 - result.year) ** 2
        result['power_per_liter'] = 1000 * result.max_power / result.engine.replace(0, np.nan)
        result['log_km'] = np.log1p(result.km_driven.clip(lower=0))
    return result


def infer(frame, bundle):
    missing = sorted(set(RAW) - set(frame.columns))
    if missing:
        raise ValueError('Нет столбцов: ' + ', '.join(missing))
    parsed = parse(frame[RAW].reset_index(drop=True))
    parsed[NUM] = parsed[NUM].fillna(bundle['medians'])
    parsed[['engine', 'seats']] = parsed[['engine', 'seats']].astype(int)
    return bundle['model'].predict(categories(parsed, bundle['engineered']))

