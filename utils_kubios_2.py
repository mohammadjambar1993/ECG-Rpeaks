# -*- coding: utf-8 -*-
"""
Created on Thu July 20 2023 12:00:00

@author: Alireza Hosseinzadeh
"""
import datetime
from datetime import timedelta
import os
import numpy as np
import pandas as pd

COUNTER_MAXVAL = 16777216
MAX_PODTS_DIFF = 78 
MIN_PODTS_DIFF = 72
SAMPLING_RATE = 320
CHANNEL1_CHAR = 26656
CHANNEL2_CHAR = 26657
CHANNEL3_CHAR = 26658
AVG_PACKET_POD = 74.4
SAMPLE_LENGTH = 3.125
SAMPLE_PER_PACKET = 24
# in milliseconds
INSERTED_GAP_PODRESET = 5000
def get_ecg_columns():
    ecg_columns = []
    ecg_columns.extend(['ECG'+i for i in [str(i) for i in range(1,25)]])
    # ecg_columns_final = ['Char'] + ecg_columns + [ 'PodTS', 'LeadFlag', 'LeadP', 'LeadN', 'MovementFlag','UnixTS']      
    ecg_columns_final_devtool = ['Char'] + ecg_columns+ [ 'PodTS', 'LeadFlag', 'LeadN', 'LeadP', 'quality']     
    ecg_columns_final_devtool+= [str(i) for i in range(20)]
    return ecg_columns_final_devtool
def devtool_files_sort_key(file_name):
    return (int(file_name.split('-')[-2])*(30*24*3600)+
                int(file_name.split('-')[-1][:2])*(24*3600) +
                int(file_name.split('-')[-1][4:6])*(3600) +
                int(file_name.split('-')[-1][7:9])*(60) +
                int(file_name.split('-')[-1][10:12])
                )
def merge_subject_data(root_of_csvs):
    # try:
    #     sorted_files = sorted([x for x in os.listdir(root_of_csvs) if x.endswith('csv')],
    #                         key=devtool_files_sort_key)
    # except IndexError:
    sorted_files = sorted([x for x in os.listdir(root_of_csvs) if x.endswith('csv')])
    ecg_columns_final_devtool =  get_ecg_columns()
    lii = []
    for file_path in sorted_files:
        try:
            df_temp = pd.read_csv(
                                    root_of_csvs+'/'+file_path, 
                                    skiprows=[0], 
                                    names=ecg_columns_final_devtool
                                    ).query(" Char <= 26658 and Char >= 26656").loc[:,'Char':'PodTS'].reset_index(drop=True)
            df_temp = df_temp.loc[df_temp['PodTS']!='undefined'].reset_index(drop=True)
            df_temp = df_temp.apply(lambda x: pd.to_numeric(x))
            lii.append(df_temp)
        except:
            print(f"could not read file: {file_path}, going to next file")
    df_raw_merged = pd.concat(lii, axis=0, ignore_index=True)
    # date_string = sorted_files[-1][-24:-4]

    # datetime.datetime.strptime(date_string, "%d %m, %Y")
    # last_unix =datetime.datetime.strptime(date_string, "%Y-%m-%dat%HH%MM%S").timestamp()*1000
        #  remove after first 'undefined' podts
    # return df_raw_merged, last_unix
    return df_raw_merged

def skiin_to_mv(x):
    """
    This functions transforms Skiin ecg data to mV  
    with the ADC formula of Skiin.

    Input Args:
    ----------
    x: skiin ecg sample

    Output:
    ----------
    normalized ecg sample
    """
    return (((x)/12800000)-0.5)*(((2 * 2.4) / 3.5) * 1000) 

def line_writer(input_line,file_path):
    file_txt = open(file_path, "a")
    file_txt.write(input_line)
    file_txt.write("\n")
    file_txt.close()

def create_df_kubios(root_of_csvs, skiintomv_flag, 
                     last_prev_podts,last_prev_unixts):
    df_merged  = merge_subject_data(root_of_csvs)
    # replace zero or -1000 with nan
    df_merged.loc[:,'ECG1':'ECG24'].replace({0: np.nan, -1000:np.nan}, inplace=True)
    ch1_podts = df_merged.loc[df_merged['Char']==CHANNEL1_CHAR]['PodTS'] 
    ch2_podts = df_merged.loc[df_merged['Char']==CHANNEL2_CHAR]['PodTS'] 
    ch3_podts = df_merged.loc[df_merged['Char']==CHANNEL3_CHAR]['PodTS'] 

    common_podts = ch1_podts[
        ch1_podts.isin( set(ch1_podts) &set(ch2_podts) &set(ch3_podts) )
                                ].reset_index(drop=True)
    df_common = df_merged.set_index('PodTS').loc[common_podts].reset_index(drop=False)
    diff_array = common_podts.diff()
    if np.isnan(last_prev_podts):
        diff_array[0] = 75
    else:
        diff_array[0] = common_podts.iloc[0]- last_prev_podts
        

    diff_array_reset = COUNTER_MAXVAL-common_podts.shift(1)+common_podts 
    overflow_flag_array = ( (diff_array_reset <= MAX_PODTS_DIFF) 
                            & (diff_array_reset >= MIN_PODTS_DIFF))
    reset_flag_array = (diff_array<0) & (~overflow_flag_array)
    gap_flag_array = (~( (diff_array<= MAX_PODTS_DIFF) 
                            & (diff_array >= MIN_PODTS_DIFF)) 
                        & (~overflow_flag_array)
                        & (~reset_flag_array))
    podts_corr_diff = np.zeros(common_podts.shape)+75
    podts_corr_diff[overflow_flag_array] = 75
    podts_corr_diff[gap_flag_array] = diff_array.loc[
                                        np.where(gap_flag_array==True)]
    podts_corr_diff[reset_flag_array] = INSERTED_GAP_PODRESET
    ch1_ecg = (
            df_common 
            .loc[df_common['Char']==CHANNEL1_CHAR]
            .loc[:, 'ECG1':'ECG24'].to_numpy().flatten()
    )
    ch2_ecg = (
        df_common
        .loc[df_common['Char']==CHANNEL2_CHAR]
        .loc[:, 'ECG1':'ECG24'].to_numpy().flatten()
    )
    ch3_ecg = (
        df_common
        .loc[df_common['Char']==CHANNEL3_CHAR]
        .loc[:, 'ECG1':'ECG24'].to_numpy().flatten()
    )

    pod_diff_new  = []
    gap_loc_array  = list(np.where(podts_corr_diff !=75)[0])

    ch1_ecg_new = []
    ch2_ecg_new = []
    ch3_ecg_new = []   
    if len(gap_loc_array)>0:    
        if podts_corr_diff[0]> MAX_PODTS_DIFF :
            numbers_to_insert = round((podts_corr_diff[0])/AVG_PACKET_POD)-1
            print(f"gap in the beginning, inserted {24*numbers_to_insert} samples")
            pod_diff_new.extend(numbers_to_insert*[75])
            ch1_ecg_new.extend(24*numbers_to_insert*[np.nan])       
            ch2_ecg_new.extend(24*numbers_to_insert*[np.nan])
            ch3_ecg_new.extend(24*numbers_to_insert*[np.nan]) 
        if len([x for x in gap_loc_array if x!=0])>0:
            for gap_iloc in range(len(gap_loc_array)):
                if gap_loc_array[gap_iloc]==0:
                    continue
                if gap_iloc==0:
                    prev_gap_loc =  0
                else:
                    prev_gap_loc = gap_loc_array[gap_iloc-1]
                numbers_to_insert = round((podts_corr_diff[gap_loc_array[gap_iloc]])/AVG_PACKET_POD)-1
                print(f"gap in the middle at:{gap_loc_array[gap_iloc]}, inserted {24*numbers_to_insert} samples")
                pod_diff_new.extend(podts_corr_diff[prev_gap_loc:gap_loc_array[gap_iloc]])
                pod_diff_new.extend(numbers_to_insert*[75])
                ch1_ecg_new.extend(ch1_ecg[24*prev_gap_loc:24*gap_loc_array[gap_iloc] ])
                ch1_ecg_new.extend(24*numbers_to_insert*[np.nan])

                ch2_ecg_new.extend(ch2_ecg[24*prev_gap_loc:24*gap_loc_array[gap_iloc] ])
                ch2_ecg_new.extend(24*numbers_to_insert*[np.nan])

                ch3_ecg_new.extend(ch3_ecg[24*prev_gap_loc:24*gap_loc_array[gap_iloc] ])
                ch3_ecg_new.extend(24*numbers_to_insert*[np.nan])
            pod_diff_new.extend(podts_corr_diff[gap_loc_array[-1]:])
            ch1_ecg_new.extend(ch1_ecg[24*gap_loc_array[-1]:])
            ch2_ecg_new.extend(ch2_ecg[24*gap_loc_array[-1]:])
            ch3_ecg_new.extend(ch3_ecg[24*gap_loc_array[-1]:])
            pod_diff_new = np.array(pod_diff_new)
        else:
            print("no gaps in the middle")
            pod_diff_new.extend(podts_corr_diff)
            ch1_ecg_new.extend(ch1_ecg)
            ch2_ecg_new.extend(ch2_ecg)
            ch3_ecg_new.extend(ch3_ecg)
            pod_diff_new = np.array(pod_diff_new)

    else:
        print("no gaps anywhere")
        pod_diff_new.extend(podts_corr_diff)
        ch1_ecg_new.extend(ch1_ecg)
        ch2_ecg_new.extend(ch2_ecg)
        ch3_ecg_new.extend(ch3_ecg)
        pod_diff_new = np.array(pod_diff_new)
    if np.isnan(last_prev_podts):
        # uncomment to start from current time
        # podts_corr = (pod_diff_new.cumsum()) + datetime.datetime.now().timestamp()
        # uncomment to start from 0
        podts_corr = (pod_diff_new.cumsum()) + 0
    else:
        podts_corr = (pod_diff_new.cumsum()) + last_prev_unixts

    podts_final = ( np.array([(np.arange(0 ,SAMPLE_PER_PACKET)*-3.125)[::-1]+podts_packet 
            for podts_packet in  podts_corr]).flatten())
    df_kubios = pd.DataFrame({})

    if skiintomv_flag:
        df_kubios['Ch1_ecg'] = skiin_to_mv(np.array(ch1_ecg_new))
        df_kubios['Ch2_ecg'] = skiin_to_mv(np.array(ch2_ecg_new))
        df_kubios['Ch3_ecg'] = skiin_to_mv(np.array(ch3_ecg_new))
    else:
        df_kubios['Ch1_ecg'] = np.array(ch1_ecg_new)
        df_kubios['Ch2_ecg'] = np.array(ch2_ecg_new)
        df_kubios['Ch3_ecg'] = np.array(ch3_ecg_new)

    df_kubios['Counter'] = podts_final
    # df_kubios['unix_est'] = (pd.to_datetime(df_kubios['Counter'].values, unit='ms')
    #                     .tz_localize('UTC')
    #                     .tz_convert('US/Eastern'))
    last_current_podts = common_podts.iloc[-1]
    last_current_unixts = df_kubios['Counter'].iloc[-1]
    return df_kubios, last_current_unixts, last_current_podts
