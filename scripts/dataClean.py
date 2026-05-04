import pandas as pd
import numpy as np
#INPUT DATA FILE PATH HERE
DATA_FILE_PATH = ' ' #Dowload raw openipf-latest data from https://openpowerlifting.gitlab.io/opl-csv/bulk-csv.html

def clean_data(file_path):
    # read the data from the specified file path
    data = pd.read_csv(file_path)
    # fill missing values with 0
    data = data.fillna(0)
    # drop duplicate rows
    data = data.drop_duplicates()
    data = data.drop(columns=['Squat4Kg', 'Bench4Kg', 'Deadlift4Kg'])
    # filter the data based on the specified conditions
    data = data.query(
        "Event == 'SBD' and " 
        "Equipment == 'Raw' and "
        "Date >= '2023-01-01' and " 
        "Sanctioned != 'No'" 
    )
    # Sort by GL Points
    data = data.sort_values(by='Goodlift', ascending=False)
    data.to_csv('cleanedData/cleaned_openipfData.csv', index=False)
    return data

def combine_data(file_path):
    data = pd.read_csv(file_path)
    data['Date'] = pd.to_datetime(data['Date'])
    data = data.sort_values(by=['Name', 'Date'])
    #Calculate the cumulative count of meets for each lifter
    meet_counts = data.groupby('Name').cumcount() + 1
    data['MeetCount'] = meet_counts

    #Calcuate the standard deviation of bodyweight for each lifter and merge it back to the original data
    bw_std = data.groupby('Name')['BodyweightKg'].std().reset_index(name='BodyweightKg_Std')
    bw_std['BodyweightKg_Std'] = bw_std['BodyweightKg_Std'].fillna(0)
    data = data.merge(bw_std, on='Name', how='left')

    cols_to_lag = ['Goodlift', 'BodyweightKg', 'TotalKg']

    for i in range(1, 4):
        for col in cols_to_lag:
            # Group by the lifter's name, then shift 'i' rows down
            data[f'Prev_Meet_{i}_{col}'] = data.groupby('Name')[col].shift(i)

    data_ready_for_ml = data.dropna(subset=['Prev_Meet_3_Goodlift']).copy()
    data_ready_for_ml = data_ready_for_ml.drop_duplicates(subset=['Name'], keep='last')
    data_ready_for_ml = data_ready_for_ml.sort_values(by='Goodlift', ascending=False)
    data_ready_for_ml = data_ready_for_ml.rename(columns={'Goodlift': 'Max_GL'})
    data_ready_for_ml = data_ready_for_ml[['Name', 'Sex', 'Age', 'BodyweightKg', 'BodyweightKg_Std', 'MeetCount', 'Max_GL',
                                           'Prev_Meet_1_Goodlift', 'Prev_Meet_2_Goodlift', 'Prev_Meet_3_Goodlift']]
    data_ready_for_ml.to_csv('cleanedData/data_ready_for_ml.csv', index=False)

#Creates data_ready_for_ml.csv which is the input for all ML models
clean_data(DATA_FILE_PATH)
combine_data('cleanedData/cleaned_openipfData.csv')

