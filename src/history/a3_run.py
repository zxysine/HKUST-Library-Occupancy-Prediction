"""HKUST A3 experiment. Reproduce from frozen data with --mode full or --mode smoke."""
import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
import platform
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / 'data'
RESULTS = ROOT / 'results'
FIT_START = pd.Timestamp('2023-04-01')
FIT_END = pd.Timestamp('2025-07-01')
VALID_END = pd.Timestamp('2026-01-01')
PRIMARY_END = pd.Timestamp('2026-09-30')
DATA_END = pd.Timestamp('2026-11-17')
HISTORY = 168
SEED = 20261117


def read_rows(name):
    return json.loads((DATA / name).read_text())['result'][0]['data']


def make_calendar(index):
    context = json.loads((DATA / 'context.json').read_text())
    frame = pd.DataFrame(index=index)
    frame['phase'] = 'interterm'
    for spec in json.loads((DATA / 'calendar_periods.json').read_text()):
        # Breaks override the longer Spring class range.
        for name in ['fall_classes', 'spring_classes', 'winter_term', 'summer_term',
                     'fall_study_break', 'spring_study_break', 'spring_midterm_break',
                     'fall_exams', 'spring_exams']:
            bounds = spec['periods'][name]
            mask = (index >= bounds['start']) & (index < pd.Timestamp(bounds['end']) + pd.Timedelta(days=1))
            frame.loc[mask, 'phase'] = name
    holidays = pd.to_datetime(json.loads((DATA / 'holidays.json').read_text()))
    frame['holiday'] = index.normalize().isin(holidays).astype(int)
    frame['weekday'] = index.dayofweek
    frame['hour'] = index.hour
    frame['academic_year'] = index.year - (index.month < 9)
    sizes = {int(k): v for k, v in context['population_by_academic_start_year'].items()}
    frame['population'] = frame.academic_year.map(sizes).astype(float)
    frame['population_lagged'] = frame.population.where(frame.academic_year != 2025, sizes[2024])
    frame['normal_classes'] = (frame.phase.isin(['fall_classes', 'spring_classes']) & (frame.holiday == 0)).astype(int)
    frame['major_class_day'] = ((frame.normal_classes == 1) & (frame.weekday < 5)).astype(int)
    # Reference schedule, never a closure mask or zero-entry assignment.
    starts = np.select([index.dayofweek < 5, index.dayofweek == 5], [8, 9], default=10)
    stops = np.where(index.dayofweek < 5, 23, 21)
    frame['G_reference_open'] = ((frame.normal_classes == 1) & (index.hour >= starts) & (index.hour < stops)).astype(int)
    frame['G_reference_applicable'] = frame.normal_classes
    return frame


def load_data():
    gate = pd.concat([pd.DataFrame(read_rows(f'gate_{year}.json')) for year in range(2023, 2027)], ignore_index=True)
    gate['timestamp'] = pd.to_datetime(gate.daystr) + pd.to_timedelta(gate.hour.astype(int), unit='h')
    assert gate.timestamp.is_unique
    assert gate.entries.ge(0).all()
    end = min(gate.timestamp.max().floor('D') + pd.Timedelta(hours=23), DATA_END - pd.Timedelta(hours=1))
    index = pd.date_range('2023-01-01', end, freq='h')
    arrivals = gate.set_index('timestamp').entries.astype(float).reindex(index)
    calendar = make_calendar(index)
    census = pd.concat([pd.DataFrame(read_rows(f'headcount_{year}.json')) for year in range(2023, 2027)], ignore_index=True)
    census['timestamp'] = pd.to_datetime(census.timestamp)
    assert census.timestamp.is_unique
    census = census.set_index('timestamp').sort_index().loc[:end]
    census['primary_hour'] = np.where(census.index < '2025-02-01', 15, 16)
    census['main_time'] = census.index.hour == census.primary_hour
    census['complete_schema'] = (census.rows == 21) & (census.floors == 9) & (census.numeric_rows == 20)
    census['reason'] = np.select([~census.complete_schema, census.people == 0],
                                 ['incomplete_or_changed_schema', 'all_zero_unverified'], default='eligible')
    census['primary_eligible'] = census.complete_schema & census.people.gt(0) & census.main_time
    assert calendar.population.notna().all()
    return arrivals, calendar, census


class EntryModel:
    def __init__(self, arrivals, calendar):
        self.arrivals = arrivals
        self.calendar = calendar
        self.index = arrivals.index
        self.lags = pd.concat([arrivals.shift(168 * week) for week in range(1, 9)], axis=1)
        self.cache = {}
        self.fit_log = []

    def features(self, family='base', weeks=4, class_window=30, lagged_population=False, opening=False):
        key = (family, weeks, class_window, lagged_population, opening)
        if key in self.cache:
            return self.cache[key]
        c = self.calendar
        past_week = self.lags.iloc[:, 0]
        average = self.lags.iloc[:, :weeks].mean(axis=1)
        x = {}
        for hour in range(1, 24):
            x[f'hour_{hour}'] = (c.hour == hour).astype(float)
        for day in range(1, 7):
            x[f'weekday_{day}'] = (c.weekday == day).astype(float)
        x['previous_week'] = past_week.fillna(0)
        x['historical_average'] = average.fillna(0)
        x['previous_week_missing'] = past_week.isna().astype(float)
        x['historical_average_missing'] = average.isna().astype(float)
        if family != 'base':
            for phase in sorted(c.phase.unique()):
                if phase == 'interterm':
                    continue
                mask = (c.phase == phase).astype(float)
                x[f'phase_{phase}'] = mask
                for block in range(1, 6):
                    x[f'{phase}_block_{block}'] = mask * (c.hour // 4 == block)
            x['holiday'] = c.holiday
            x['holiday_weekend'] = c.holiday * (c.weekday >= 5)
            x['exam_weekend'] = c.phase.isin(['fall_exams', 'spring_exams']).astype(float) * (c.weekday >= 5)
        if family in ['population', 'classes']:
            x['student_population'] = c.population_lagged if lagged_population else c.population
        if family == 'classes':
            slots = json.loads((DATA / 'context.json').read_text())['class_schedule']['regular_slots_as_supplied']
            hours = c.hour.to_numpy() * 60
            for i, (begin, end) in enumerate(slots):
                for event, minute, left, right in [
                    ('before_start', int(begin[:2]) * 60 + int(begin[3:]), -30, 0),
                    ('after_end', int(end[:2]) * 60 + int(end[3:]), 0, class_window)]:
                    overlap = np.maximum(0, np.minimum(hours + 60, minute + right) - np.maximum(hours, minute + left)) / 60
                    exposure = overlap * c.major_class_day.to_numpy()
                    name = f'class_{i}_{event}'
                    x[name] = exposure
                    for day in range(1, 5):
                        x[f'{name}_weekday_{day}'] = exposure * (c.weekday == day)
        if opening:
            x['G_reference_open'] = c.G_reference_open
            x['G_reference_applicable'] = c.G_reference_applicable
        x = pd.DataFrame(x, index=self.index)
        values = x.to_numpy(dtype=float)
        self.cache[key] = values, x.columns.tolist()
        return self.cache[key]

    def fit_predict(self, end, family='base', weeks=4, months=0, alpha=100.0,
                    class_window=30, lagged_population=False, opening=False, warmup=False):
        start = pd.Timestamp('2023-01-01') if warmup else FIT_START
        if months:
            start = max(start, end - pd.DateOffset(months=months))
        fit = (self.index >= start) & (self.index < end) & self.arrivals.notna()
        assert fit.sum() > 100 and self.index[fit].max() < end
        x, names = self.features(family, weeks, class_window, lagged_population, opening)
        mean = x[fit].mean(axis=0)
        scale = x[fit].std(axis=0)
        scale[scale < 1e-10] = 1
        train = np.column_stack([np.ones(fit.sum()), (x[fit] - mean) / scale])
        y = self.arrivals.to_numpy()[fit]
        if alpha == 0:
            coef = np.linalg.lstsq(train, y, rcond=None)[0]
        else:
            penalty = np.eye(train.shape[1]) * alpha
            penalty[0, 0] = 0
            coef = np.linalg.solve(train.T @ train + penalty, train.T @ y)
        prediction = np.maximum(0, coef[0] + ((x - mean) / scale) @ coef[1:])
        self.fit_log.append({'end_exclusive': str(end), 'start': str(start), 'rows': int(fit.sum()),
            'family': family, 'weeks': weeks, 'months': months, 'alpha': alpha,
            'class_window': class_window, 'lagged_population': lagged_population,
            'opening': opening, 'features': len(names)})
        assert np.isfinite(prediction).all()
        coefficients = pd.DataFrame({'feature': ['intercept'] + names, 'standardized_coefficient': coef})
        return prediction, coefficients


def historical_imputation(model):
    values = model.arrivals.to_numpy().copy()
    provenance = []
    for month in pd.date_range('2023-03-01', FIT_END, freq='MS'):
        end = month + pd.offsets.MonthBegin(1) if month < FIT_END else DATA_END
        mask = (model.index >= month) & (model.index < end) & np.isnan(values)
        prediction, _ = model.fit_predict(month, alpha=0, warmup=True)
        values[mask] = prediction[mask]
        provenance.append({'gap_start': str(month), 'gap_end_exclusive': str(end), 'fit_end_exclusive': str(month),
                           'imputed_hours': int(mask.sum())})
    # Only January-February warmup remains undefined. Scored occupancy windows begin after April 1.
    assert np.isfinite(values[model.index >= '2023-03-01']).all()
    return values, provenance


def occupancy_inputs(times, index, arrivals, history, prediction, shift=0, reconstruct=False):
    positions = index.get_indexer(times)
    lag = np.arange(HISTORY)
    ids = positions[:, None] - 1 - lag + shift
    assert ids.min() >= 0 and ids.max() < len(index)
    observed = arrivals.to_numpy()[ids]
    prior = history[ids]
    midnight = index.get_indexer(times.normalize())[:, None]
    mixed = prior if reconstruct else np.where(ids >= midnight, prediction[ids], prior)
    assert np.isfinite(mixed).all()
    missing = np.isnan(observed).sum(axis=1)
    return mixed, missing


def duration_weights(name, parameter):
    lag = np.arange(HISTORY)
    return (lag < parameter).astype(float) if name == 'D0' else (1 - parameter) ** lag


def fit_durations(times, truth, index, arrivals, history):
    past, _ = occupancy_inputs(times, index, arrivals, history, history, reconstruct=True)
    choices = {'D0': np.arange(1, 13), 'D1': np.round(np.arange(.08, 1.0001, .005), 3)}
    selected = {}
    losses = []
    for name, grid in choices.items():
        for parameter in grid:
            pred = past @ duration_weights(name, parameter)
            mse = np.mean((pred - truth) ** 2)
            losses.append({'model': name, 'parameter': float(parameter), 'train_MSE': float(mse)})
        subset = [row for row in losses if row['model'] == name]
        selected[name] = min(subset, key=lambda row: row['train_MSE'])['parameter']
    return selected, pd.DataFrame(losses)


def metric(actual, prediction):
    actual, prediction = np.asarray(actual), np.asarray(prediction)
    valid = np.isfinite(actual) & np.isfinite(prediction)
    error = prediction[valid] - actual[valid]
    return {'n': int(valid.sum()), 'MAE': float(np.abs(error).mean()),
            'RMSE': float(np.sqrt(np.mean(error ** 2))), 'bias': float(error.mean())}


def calendar_average(model, weeks=8):
    values = model.lags.iloc[:, :weeks].to_numpy()
    phases = model.calendar.phase.to_numpy()
    holidays = model.calendar.holiday.to_numpy()
    compatible = []
    for k in range(1, weeks + 1):
        compatible.append((model.calendar.phase.shift(168 * k).to_numpy() == phases) &
                          (model.calendar.holiday.shift(168 * k).to_numpy() == holidays))
    values = np.where(np.column_stack(compatible), values, np.nan)
    count = np.isfinite(values).sum(axis=1)
    total = np.nansum(values, axis=1)
    return np.divide(total, count, out=np.full(len(values), np.nan), where=count > 0)


def config_grid():
    return [{'family': 'classes', 'weeks': weeks, 'months': months, 'alpha': alpha, 'class_window': window}
            for weeks, months, alpha, window in itertools.product([2, 4, 8], [12, 24, 0], [.1, 100, 1000], [30, 90])]


def config_name(config):
    return '_'.join(str(config[key]) for key in ['weeks', 'months', 'alpha', 'class_window'])


def main(mode):
    started = time.monotonic()
    RESULTS.mkdir(exist_ok=True)
    arrivals, calendar, census = load_data()
    model = EntryModel(arrivals, calendar)
    history, imputation_log = historical_imputation(model)
    eligible = census[census.primary_eligible & (census.index >= FIT_START)]
    train = eligible[eligible.index < FIT_END]
    parameters, losses = fit_durations(train.index, train.people.to_numpy(), arrivals.index, arrivals, history)
    smoke = {'gate_hours_observed': int(arrivals.notna().sum()), 'latest_gate_hour': str(arrivals.index[-1]),
             'eligible_primary_headcounts': len(eligible), 'train_primary_headcounts': len(train),
             'duration_parameters': parameters, 'mode': mode}
    if mode == 'smoke':
        pred, _ = model.fit_predict(FIT_END, family='classes')
        times = eligible.index[(eligible.index >= FIT_END) & (eligible.index < FIT_END + pd.Timedelta(days=14))]
        z, _ = occupancy_inputs(times, arrivals.index, arrivals, history, pred)
        smoke['first_validation_D1'] = metric(eligible.loc[times, 'people'], z @ duration_weights('D1', parameters['D1']))
        (RESULTS / 'smoke.json').write_text(json.dumps(smoke, indent=2))
        print(json.dumps(smoke, indent=2), flush=True)
        return
    # Forward-only folds within the original training period.
    folds = [('2024-01-01','2024-04-01'), ('2024-07-01','2024-10-01'), ('2025-01-01','2025-04-01')]
    grid = config_grid()
    tuning = []
    for j, config in enumerate(grid):
        for start, stop in folds:
            pred, _ = model.fit_predict(pd.Timestamp(start), **config)
            mask = (arrivals.index >= start) & (arrivals.index < stop) & arrivals.notna()
            tuning.append({'config': config_name(config), 'fold_start': start, **config,
                           **metric(arrivals.to_numpy()[mask], pred[mask])})
        if j % 15 == 0:
            print('CV configurations', j + 1, '/', len(grid), flush=True)
    tuning = pd.DataFrame(tuning)
    ranking = tuning.groupby('config', sort=False).apply(lambda z: np.average(z.MAE, weights=z.n), include_groups=False).sort_values()
    shortlist = set(ranking.index[:5])
    validation = []
    valid_mask = (arrivals.index >= FIT_END) & (arrivals.index < VALID_END) & arrivals.notna()
    for config in grid:
        if config_name(config) in shortlist:
            pred, _ = model.fit_predict(FIT_END, **config)
            validation.append({'config': config_name(config), **config,
                               **metric(arrivals.to_numpy()[valid_mask], pred[valid_mask])})
    validation = pd.DataFrame(validation).sort_values(['MAE', 'RMSE'])
    selected = {key: validation.iloc[0][key] for key in ['family','weeks','months','alpha','class_window']}
    for key in ['weeks','months','class_window']:
        selected[key] = int(selected[key])
    selected['alpha'] = float(selected['alpha'])
    forecasts = pd.DataFrame({'actual': arrivals}, index=arrivals.index)
    coefficients = []
    baseline_regression, coef = model.fit_predict(FIT_END, alpha=0)
    forecasts['A2'] = baseline_regression
    forecasts['A0'] = model.lags.iloc[:,0].fillna(pd.Series(baseline_regression,index=arrivals.index))
    forecasts['A1'] = model.lags.iloc[:,:4].mean(axis=1).fillna(pd.Series(baseline_regression,index=arrivals.index))
    forecasts['A1_calendar'] = pd.Series(calendar_average(model),index=arrivals.index).fillna(forecasts.A1)
    for name, family in [('A3a','calendar'),('A3b','population'),('A3c','classes')]:
        pred, coef = model.fit_predict(FIT_END, family=family)
        forecasts[name] = pred
        coefficients.append(coef.assign(model=name))
    for name, extra in [('A3d',{}), ('A3d_lagged_population',{'lagged_population':True}),
                        ('A3d_opening_reference',{'opening':True})]:
        pred, coef = model.fit_predict(FIT_END, **selected, **extra)
        forecasts[name] = pred
        coefficients.append(coef.assign(model=name))
    # Final A3 may retain the smaller model if validation MAE is lower.
    candidate_names = ['A3a','A3b','A3c','A3d']
    candidate_validation = [{'model':name, **metric(arrivals.to_numpy()[valid_mask],forecasts.loc[valid_mask,name])}
                            for name in candidate_names]
    chosen_name = min(candidate_validation, key=lambda row:row['MAE'])['model']
    forecasts['A3_selected'] = forecasts[chosen_name]
    forecasts['phase'] = calendar.phase
    forecasts['holiday'] = calendar.holiday
    forecasts['academic_year'] = calendar.academic_year
    forecasts['observed'] = arrivals.notna()
    # Published main census series is the common truth for the occupancy model comparison.
    predictions = eligible[['people']].rename(columns={'people':'actual'}).copy()
    predictions['weekly_headcount'] = eligible.people.reindex(predictions.index-pd.Timedelta(days=7)).to_numpy()
    for name in [col for col in forecasts.columns if col.startswith('A')]:
        z, missing = occupancy_inputs(predictions.index, arrivals.index, arrivals, history, forecasts[name].to_numpy())
        for duration, parameter in parameters.items():
            predictions[f'{name}_{duration}'] = z @ duration_weights(duration, parameter)
    observed_z, missing = occupancy_inputs(predictions.index, arrivals.index, arrivals, history, history, reconstruct=True)
    predictions['missing_past168'] = missing
    ids = arrivals.index.get_indexer(predictions.index)[:,None]-1-np.arange(24)
    predictions['missing_past24'] = np.isnan(arrivals.to_numpy()[ids]).sum(axis=1)
    for duration, parameter in parameters.items():
        predictions[f'reconstruction_{duration}'] = observed_z @ duration_weights(duration, parameter)
    predictions['phase'] = calendar.phase.reindex(predictions.index)
    predictions['holiday'] = calendar.holiday.reindex(predictions.index)
    # Validation chooses the duration model once, using final selected entry forecasts.
    v = (predictions.index >= FIT_END) & (predictions.index < VALID_END)
    duration_choice = min(parameters, key=lambda d:metric(predictions.actual[v], predictions.loc[v,f'A3_selected_{d}'])['MAE'])
    forecasts['split'] = np.select([forecasts.index < FIT_START, forecasts.index < FIT_END, forecasts.index < VALID_END,
                                   forecasts.index < PRIMARY_END], ['warmup','train','validation','historical'], default='updated')
    predictions['split'] = forecasts.split.reindex(predictions.index)
    entry_scores, occupancy_scores, slices = [], [], []
    for split in ['validation','historical','updated']:
        mask = (forecasts.split == split) & arrivals.notna()
        for name in [col for col in forecasts if col.startswith('A')]:
            entry_scores.append({'split':split,'model':name,**metric(arrivals[mask],forecasts.loc[mask,name])})
        part = predictions[predictions.split == split]
        common = part[part.weekly_headcount.notna()]
        for subset, z in [('all_eligible',part),('common_weekly',common),
                          ('past24_complete',part[part.missing_past24==0]),('past168_complete',part[part.missing_past168==0])]:
            if z.empty:
                continue
            for name in [col for col in predictions if col.startswith('A') or col.startswith('reconstruction') or col=='weekly_headcount']:
                occupancy_scores.append({'split':split,'subset':subset,'model':name,**metric(z.actual,z[name])})
        for factor in ['phase','holiday']:
            for value,z in forecasts.loc[mask].groupby(factor):
                for name in ['A0','A2','A3a','A3b','A3c','A3d','A3_selected']:
                    slices.append({'task':'entries','split':split,'factor':factor,'value':value,'model':name,**metric(z.actual,z[name])})
        for factor,groups in [('weekday',forecasts.index.dayofweek),('hour',forecasts.index.hour)]:
            for value,z in forecasts.loc[mask].groupby(np.asarray(groups)[mask]):
                for name in ['A0','A2','A3_selected']:
                    slices.append({'task':'entries','split':split,'factor':factor,'value':str(value),'model':name,**metric(z.actual,z[name])})
        for factor in ['phase','holiday']:
            for value,z in part.groupby(factor):
                for name in ['A0_D1',f'A3_selected_{duration_choice}','weekly_headcount']:
                    slices.append({'task':'occupancy','split':split,'factor':factor,'value':value,'model':name,**metric(z.actual,z[name])})
    # Hourly occupancy curves: timestamp denotes occupancy time; arrivals retain interval-start times.
    curves = pd.DataFrame(index=arrivals.index[arrivals.index >= VALID_END])
    for chunk in np.array_split(np.arange(len(curves)), 12):
        times = curves.index[chunk]
        for name in ['A0','A3_selected']:
            z,_ = occupancy_inputs(times,arrivals.index,arrivals,history,forecasts[name].to_numpy())
            for duration, parameter in parameters.items():
                curves.loc[times,f'{name}_{duration}'] = z @ duration_weights(duration,parameter)
    curves['manual_primary'] = predictions.actual.reindex(curves.index)
    # Timing sensitivity shifts only the reconstruction. It never chooses the true timestamp convention.
    sensitivity = []
    targets = predictions.index[predictions.split=='historical']
    for shift in [-1,0,1]:
        z,_=occupancy_inputs(targets,arrivals.index,arrivals,history,history,shift=shift,reconstruct=True)
        sensitivity.append({'test':'bucket_alignment','setting':shift,**metric(predictions.actual.reindex(targets),z@duration_weights('D1',parameters['D1']))})
    for name in ['A3d','A3d_lagged_population','A3d_opening_reference']:
        mask = (forecasts.split == 'historical') & arrivals.notna()
        sensitivity.append({'test':'entry_features','setting':name,**metric(arrivals[mask],forecasts.loc[mask,name])})
    with_zeros = census[census.complete_schema & census.main_time & (census.index>=FIT_START) & (census.index<FIT_END)]
    zero_parameters,_ = fit_durations(with_zeros.index,with_zeros.people.to_numpy(),arrivals.index,arrivals,history)
    for duration, parameter in zero_parameters.items():
        z,_=occupancy_inputs(targets,arrivals.index,arrivals,history,forecasts.A3_selected.to_numpy())
        sensitivity.append({'test':'include_zero_training_census','setting':duration,'parameter':parameter,
                            **metric(predictions.actual.reindex(targets),z@duration_weights(duration,parameter))})
    # Non-primary census hours are diagnostic only, without changing fitted parameters or selection.
    secondary = census[census.complete_schema & census.people.gt(0) & ~census.main_time & (census.index>=VALID_END)]
    z,_=occupancy_inputs(secondary.index,arrivals.index,arrivals,history,forecasts.A3_selected.to_numpy())
    secondary=secondary[['people']].rename(columns={'people':'actual'})
    secondary['prediction']=z@duration_weights(duration_choice,parameters[duration_choice])
    secondary['hour']=secondary.index.hour
    # Day blocks preserve within-day dependence for paired error uncertainty.
    difference = []
    rng = np.random.default_rng(SEED)
    for task, table, actual_col, candidate, baseline in [
        ('entries',forecasts[forecasts.split=='historical'],'actual','A3_selected','A0'),
        ('occupancy',predictions[(predictions.split=='historical') & predictions.weekly_headcount.notna()],
         'actual',f'A3_selected_{duration_choice}','weekly_headcount')]:
        tmp=table[[actual_col,candidate,baseline]].dropna()
        delta=(tmp[candidate]-tmp[actual_col]).abs()-(tmp[baseline]-tmp[actual_col]).abs()
        days=delta.groupby(tmp.index.normalize()).mean().to_numpy()
        bootstrap=np.array([rng.choice(days,size=len(days),replace=True).mean() for _ in range(2000)])
        difference.append({'task':task,'candidate':candidate,'baseline':baseline,'days':len(days),
            'mean_daily_MAE_difference':float(days.mean()),'ci_low':float(np.quantile(bootstrap,.025)),
            'ci_high':float(np.quantile(bootstrap,.975)),'note':'Day-block descriptive interval; adjacent-day dependence not fully modelled.'})
    outputs = {'entry_predictions.csv':forecasts,'occupancy_predictions.csv':predictions,'calendar_hourly.csv':calendar,
        'headcount_audit.csv':census,'entry_metrics.csv':pd.DataFrame(entry_scores),'occupancy_metrics.csv':pd.DataFrame(occupancy_scores),
        'slice_metrics.csv':pd.DataFrame(slices),'tuning_cv.csv':tuning,'tuning_validation.csv':validation,
        'ablation_validation.csv':pd.DataFrame(candidate_validation),'duration_training_loss.csv':losses,
        'hourly_occupancy_curves.csv':curves,'sensitivity.csv':pd.DataFrame(sensitivity),
        'secondary_headcounts.csv':secondary,'paired_differences.csv':pd.DataFrame(difference),
        'coefficients.csv':pd.concat(coefficients,ignore_index=True)}
    for filename, frame in outputs.items():
        frame.to_csv(RESULTS/filename,index=filename in ['entry_predictions.csv','occupancy_predictions.csv','calendar_hourly.csv',
            'headcount_audit.csv','hourly_occupancy_curves.csv','secondary_headcounts.csv'],index_label='timestamp')
    source_hashes={str(path.relative_to(ROOT)):hashlib.sha256(path.read_bytes()).hexdigest() for path in sorted(DATA.glob('*.json'))}
    meta={**smoke,'selected_A3_model':chosen_name,'selected_A3d_configuration':selected,'selected_duration':duration_choice,
        'imputation_log':imputation_log,'fit_log':model.fit_log,'cv_folds':folds,'configurations':len(grid),
        'source_sha256':source_hashes,'python':sys.version,'platform':platform.platform(),'seconds':time.monotonic()-started,
        'forecast_issue':'00:00 of target date; 16:00 target has 16-hour horizon',
        'population_vintage':'Academic-year retrospective values, release dates unverified; 2025 lagged-value sensitivity included',
        'time_alignment':'Assumed hour h labels [h,h+1); +/-1 reconstruction sensitivity retained',
        'evaluation_status':'2026 historical comparison and updated diagnostic backtest; not pristine final test',
        'all_zero_census_policy':'Unverified all-zero primary censuses excluded; training sensitivity included',
        'scope':'Published nine-floor-category composite includes outdoor subareas; exact boundary alignment unverified'}
    (RESULTS/'experiment.json').write_text(json.dumps(meta,indent=2))
    print('SELECTED',chosen_name,selected,'duration',duration_choice,parameters,flush=True)
    print(pd.DataFrame(entry_scores).query("split=='historical'").round(2).to_string(index=False),flush=True)
    print(pd.DataFrame(occupancy_scores).query("split=='historical' and subset=='common_weekly'").round(2).to_string(index=False),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--mode',choices=['smoke','full'],default='full')
    main(parser.parse_args().mode)
