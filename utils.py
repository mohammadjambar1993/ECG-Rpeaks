import os
import scipy.signal as signal
import numpy as np
import pandas as pd
import wfdb 
from wfdb import processing
import matplotlib.pyplot as plt


def norm_amp(signal):
    """
    This functions returns the normalized signal by
    division by the maximum of the absolute values of the elements.
    
    Input Args:
    ----------
    signal: array of input signal

    output:
    ----------
    normalized array

    """
    normalized_signal = np.array(signal) / max(abs(signal)) 
    
    return normalized_signal
######################### Correct Rpeaks ##################################
    
def correct_rpeaks(data=None, rpeaks=None, sampling_rate=500., tol=0.05):
    """Correct R-peak locations to the maximum within a tolerance.

    Parameters
    ----------
    signal : array
        ECG signal.
    rpeaks : array
        R-peak location indices.
    sampling_rate : int, float, optional
        Sampling frequency (Hz).
    tol : int, float, optional
        Correction tolerance (seconds).

    Returns
    -------
    rpeaks : array
        Cerrected R-peak location indices.

    Notes
    -----
    * The tolerance is defined as the time interval :math:`[R-tol, R+tol[`.

    """

    # check inputs
    if data is None:
        raise TypeError("Please specify an input signal.")

    if rpeaks is None:
        raise TypeError("Please specify the input R-peaks.")

    tol = int(tol * sampling_rate)
    length = len(data)

    newR = []
    for r in rpeaks:
        a = r - tol
        if a < 0:
            continue
        b = r + tol
        if b > length:
            break
        # if (data[a]+data[b])/2:
        newR.append(a + np.argmax((data[a:b])))

    newR = sorted(list(set(newR)))
    newR = np.array(newR, dtype='int')

    return newR

######################### Filter Signal ######################################

def filter_signal(data=None,
                 filter_type='lfilter',
                  band='lowpass',
                  order=None,
                  frequency=None,
                  sampling_rate=500.):
    """Filter a signal according to the given parameters.

    Parameters
    ----------
    signal : array
        Signal to filter.
    band : str
        Band type:
            * Low-pass filter ('lowpass');
            * High-pass filter ('highpass');
            * Band-pass filter ('bandpass');
            * Band-stop filter ('bandstop').
    order : int
        Order of the filter.
    frequency : int, float, list, array
        Cutoff frequencies; format depends on type of band:
            * 'lowpass' or 'bandpass': single frequency;
            * 'bandpass' or 'bandstop': pair of frequencies.
    sampling_rate : int, float, optional
        Sampling frequency (Hz).


    Returns
    -------
    signal : array
        Filtered signal.


    Notes
    -----
    * Uses a forward-backward filter implementation. Therefore, the combined
      filter has linear phase.

    """

    # check inputs
    if data is None:
        raise TypeError("Please specify a signal to filter.")

    
    # Get Nyquist Frequency (Fs/2)
    nyqfrequency = 2. * float(frequency) / float(sampling_rate)

    # get coeffs
    b, a = [], []

    # Butterworth filter
    b, a = signal.butter(N=order,
                     Wn=nyqfrequency,
                     btype=band,
                     analog=False,
                     output='ba')

    # forward-backward filter for saved signal post-processing
    #filtered = sig.filtfilt(b, a, signal)
    
    # for real-time signal processing

    if filter_type=='lfilter':
        filtered = signal.lfilter(b, a, data)
    elif filter_type=='filtfilt':
        filtered = signal.filtfilt(b, a, data)

    return filtered


def rpeak_detection_argmax(ecg, sampling_rate, 
                    filter_flag_hp=True,filter_flag_lp=False,
                     filter_type='lfilter', filter_parameters={}):
    """
    This functions finds the rpeak locations on an ecg signal.
    
    Input Args:
    ----------
    ecg: input ecg signal
    sampling_rate: sampling frequency of the signal
    filter_flag_hp: boolean parameter indicating to apply highpass filter or not
    filter_flag_lp: boolean parameter indicating to apply lowpass filter or not
    filter_type: scipysignal filter type- lfilter or filtfilt 
    filter_parameters: dictionary of parameters with these keys:
        -rp_filter_hp: high pass cutoff frequency
        -rp_filter_lp: low pass cutoff frequency

    output:
    ----------
    rpeaks: array of the location of the rpeaks
    
    """
    
    # filtering
    ecg_rpfilt = ecg
    if filter_flag_hp:
        ecg_rpfilt = filter_signal(data=ecg_rpfilt,
                                        filter_type=filter_type,
                                        band='highpass',
                                        order=4,
                                        frequency=filter_parameters['rp_filter_hp'],
                                        sampling_rate=sampling_rate)
    if filter_flag_lp:
        ecg_rpfilt = filter_signal(data=ecg_rpfilt,
                                        filter_type=filter_type,
                                        band='lowpass',
                                        order=4,
                                        frequency=filter_parameters['rp_filter_lp'],
                                        sampling_rate=sampling_rate)

    # algorithm parameters
    changeM = int(0.75 * sampling_rate)
    Miterate = int(1.75 * sampling_rate)
    v250ms = int(0.25 * sampling_rate)
    v1200ms = int(1.2 * sampling_rate)
    v1500ms = int(1.5 * sampling_rate)
    v180ms = int(0.18 * sampling_rate)
    p10ms = int(np.ceil(0.01 * sampling_rate))
    p20ms = int(np.ceil(0.02 * sampling_rate))
    err_kill = int(0.01 * sampling_rate)
    inc = 1
    mmth = 0.48 #threshold
    mmp = 0.2

    # Differentiator (1)
    y1 = [ecg_rpfilt[i] - ecg_rpfilt[i - 4] for i in range(4, len(ecg_rpfilt))]

    # Low pass filter (2)
    c = [1, 4, 6, 4, 1, -1, -4, -6, -4, -1]
    y2 = np.array([np.dot(c, y1[n - 9:n + 1]) for n in range(9, len(y1))])
    y2_len = len(y2)
    

    ### CHANGED ###
    # MM = mmth * max(y2[:Miterate]) * np.ones(3)
    # MMidx = 0
    # Th = np.mean(MM)
    # NN = mmp * min(y2[:Miterate]) * np.ones(2)
    # NNidx = 0
    # ThNew = np.mean(NN)

    if  max(y2[:Miterate])>MAX_Y2_THRESH:
        max_threshold =REF_Y2_THRESH
    elif max(y2[:Miterate])< MIN_Y2_THRESH:
        max_threshold = REF_Y2_THRESH
    else:
        max_threshold = max(y2[:Miterate])

    if  min(y2[:Miterate])< -MAX_Y2_THRESH:
        min_threshold = -REF_Y2_THRESH
    elif min(y2[:Miterate])> -MIN_Y2_THRESH:
        min_threshold = -REF_Y2_THRESH
    else:
        min_threshold = min(y2[:Miterate])

    MM = mmth * max_threshold * np.ones(3)
    MMidx = 0
    Th = np.mean(MM)
    NN = mmp * min_threshold * np.ones(2)
    NNidx = 0
    ThNew = np.mean(NN)

    
    update = False
    nthfpluss = []
    rpeaks = []

    argmax_all_list = []
    argmin_left_list = []
    argmin_right_list = []
    argmin_all_list = []
    argmax_left_list = []
    argmax_right_list = []

    peak_type_list = []
    peak_location_list = []
    qr_rs_minamp_list = []

    # Find nthf+ point
    while True:
        # If a previous intersection was found, continue the analysis from there
        if update:
            if inc * changeM + Miterate < y2_len:
                a = (inc - 1) * changeM
                b = inc * changeM + Miterate
                Mnew = mmth * max(y2[a:b]) 
                Nnew = mmp * min(y2[a:b])
            elif y2_len - (inc - 1) * changeM > v1500ms:
                a = (inc - 1) * changeM
                Mnew = mmth * max(y2[a:]) 
                Nnew = mmp * min(y2[a:])  
            if len(y2) - inc * changeM > Miterate:

                ### CHANGED ###
                
                # MM[MMidx] = Mnew if Mnew <= 1.5 * MM[MMidx - 1] else 1.1 * MM[MMidx - 1] 
                # NN[NNidx] = Nnew if abs(Nnew) <= 1.5 * abs(NN[NNidx - 1]) else 1.1 * NN[NNidx - 1]
                MM[MMidx] = Mnew if (  ( (Mnew > MIN_Y2_THRESH) &
                                         (Mnew < MAX_Y2_THRESH) ) )  else MM[MMidx - 1]
                NN[NNidx] = Nnew if (  (abs(Nnew) > MIN_Y2_THRESH ) & 
                                     (abs(Nnew) < MAX_Y2_THRESH ) ) else NN[NNidx - 1]

            MMidx = np.mod(MMidx + 1, len(MM))
            NNidx = np.mod(NNidx + 1, len(NN))
            Th = np.mean(MM)
            ThNew = np.mean(NN)
            inc += 1
            update = False
        if nthfpluss:
            lastp = nthfpluss[-1] + 1
            if lastp < (inc - 1) * changeM:
                lastp = (inc - 1) * changeM
            y22 = y2[lastp:inc * changeM + err_kill]
            # find intersection with Th
            try:
                nthfplus = np.intersect1d(np.nonzero(y22 > Th)[0], np.nonzero(y22 < Th)[0] - 1)[0]
            except IndexError:
                if inc * changeM > len(y2):
                    break
                else:
                    update = True
                    continue
            # adjust index
            nthfplus += int(lastp)
            # if a previous R peak was found:
            if rpeaks:
                # check if intersection is within the 200-1200 ms interval. Modification: 300 ms -> 200 bpm
                if nthfplus - rpeaks[-1] > v250ms and nthfplus - rpeaks[-1] < v1200ms:
                    pass
                # if new intersection is within the <200ms interval, skip it. Modification: 300 ms -> 200 bpm
                elif nthfplus - rpeaks[-1] < v250ms:
                    nthfpluss += [nthfplus]
                    continue
        # no previous intersection, find the first one
        else:
            try:
                aux = np.nonzero(y2[(inc - 1) * changeM:inc * changeM + err_kill] > Th)[0]
                bux = np.nonzero(y2[(inc - 1) * changeM:inc * changeM + err_kill] < Th)[0] - 1
                nthfplus = int((inc - 1) * changeM) + np.intersect1d(aux, bux)[0]
            except IndexError:
                if inc * changeM > len(y2):
                    break
                else:
                    update = True
                    continue
        nthfpluss += [nthfplus]
        # Define 160ms search region
        windowW = np.arange(nthfplus, nthfplus + v180ms)
        # Check if the condition y2[n] < Th holds for a specified
        # number of consecutive points (experimentally we found this number to be at least 10 points)"
        i, f = windowW[0], windowW[-1] if windowW[-1] < len(y2) else -1
        hold_points = np.diff(np.nonzero(y2[i:f] < ThNew)[0])
        cont = 0
        for hp in hold_points:
            if hp == 1:
                cont += 1
                if cont == p10ms - 1:  # -1 is because diff eats a sample
                    # max_shift = p20ms  # looks for X's max a bit to the right
                    max_shift =int( sampling_rate*0.04)  # looks for X's max a bit to the right

                    if nthfpluss[-1] > max_shift:
                        WL_QRS = int(WL_QRS_second* sampling_rate)

                        # which signal to do the max min operations on
                        chosen_signal = ecg
                        argmax_all = np.argmax(chosen_signal[i - max_shift:f])
                        argmin_left =( np.argmin(chosen_signal[max(0,i - max_shift+ argmax_all-WL_QRS):
                                                            i - max_shift+argmax_all])+
                                        max(0,i- max_shift+ argmax_all-WL_QRS) )
                        argmin_right = (np.argmin(chosen_signal[i - max_shift+argmax_all:
                                                            i - max_shift+argmax_all+WL_QRS])+
                                        i - max_shift+argmax_all)
                        
                        argmin_all = np.argmin(chosen_signal[i - max_shift:f])
                        argmax_left = (np.argmax(chosen_signal[max(0,i-max_shift+ argmin_all-WL_QRS):
                                                            i-max_shift+argmin_all]) +
                                        max(0,i - max_shift+ argmin_all-WL_QRS) )
                        argmax_right = (np.argmax(chosen_signal[i - max_shift+argmin_all
                                                            :i - max_shift+argmin_all+WL_QRS])+
                                        i - max_shift+argmin_all)
                        argmin_all+=(i-max_shift)
                        argmax_all+=(i-max_shift)

                        argmax_all_list.append(argmax_all)
                        argmin_left_list.append(argmin_left)
                        argmin_right_list.append(argmin_right)
                        argmin_all_list.append(argmin_all)
                        argmax_left_list.append(argmax_left)
                        argmax_right_list.append(argmax_right)
                        
                        min_qrs_argmax = min(chosen_signal[argmax_all]-chosen_signal[argmin_right],
                                            chosen_signal[argmax_all]-chosen_signal[argmin_left] )
                        
                        min_qrs_argmin = min(chosen_signal[argmax_right]- chosen_signal[argmin_all],
                                            chosen_signal[argmax_left]- chosen_signal[argmin_all] )

                        if min_qrs_argmax> 2* min_qrs_argmin and min_qrs_argmax>LOWER_THRESH_CODE:
                            peak_type_list.append('maximum')
                            peak_location_list.append(argmax_all)
                            qr_rs_minamp_list.append(min_qrs_argmax)
                        elif min_qrs_argmin> 2* min_qrs_argmax and min_qrs_argmin>LOWER_THRESH_CODE:
                            peak_type_list.append('minimum')
                            peak_location_list.append(argmin_all)
                            qr_rs_minamp_list.append(min_qrs_argmin)
                        else :
                            peak_type_list.append('rejected')
                            # peak_location_list.append(int(np.floor((argmin_all+argmax_all)/2)))
                            peak_location_list.append(argmax_all)
                            qr_rs_minamp_list.append(min_qrs_argmax)
                        rpeaks += [np.argmax(ecg_rpfilt[i - max_shift:f]) + i - max_shift]
                    else:
                        try:
                            WL_QRS = int(WL_QRS_second* sampling_rate)

                            # which signal to do the max min operations on
                            chosen_signal = ecg
                            argmax_all = np.argmax(chosen_signal[i :f])
                            argmin_left =( np.argmin(chosen_signal[max(0,i + argmax_all-WL_QRS):
                                                                i +argmax_all])+
                                            max(0,i+ argmax_all-WL_QRS) )
                            argmin_right = (np.argmin(chosen_signal[i +argmax_all:
                                                                i +argmax_all+WL_QRS])+
                                            i +argmax_all)
                            
                            argmin_all = np.argmin(chosen_signal[i :f])
                            # print(i, argmin_all)
                            argmax_left = (np.argmax(chosen_signal[max(0,i+ argmin_all-WL_QRS):
                                                                i+argmin_all]) +
                                            max(0,i + argmin_all-WL_QRS) )
                            argmax_right = (np.argmax(chosen_signal[i +argmin_all
                                            :i+argmin_all+WL_QRS])+i +argmin_all)
                            argmin_all+=(i)
                            argmax_all+=(i)

                            argmax_all_list.append(argmax_all)
                            argmin_left_list.append(argmin_left)
                            argmin_right_list.append(argmin_right)
                            argmin_all_list.append(argmin_all)
                            argmax_left_list.append(argmax_left)
                            argmax_right_list.append(argmax_right)
                            
                            min_qrs_argmax = min(chosen_signal[argmax_all]-chosen_signal[argmin_right],
                                                chosen_signal[argmax_all]-chosen_signal[argmin_left] )
                            
                            min_qrs_argmin = min(chosen_signal[argmax_right]- chosen_signal[argmin_all],
                                                chosen_signal[argmax_left]- chosen_signal[argmin_all] )

                            if min_qrs_argmax> 2* min_qrs_argmin and min_qrs_argmax>LOWER_THRESH_CODE:
                                peak_type_list.append('maximum')
                                peak_location_list.append(argmax_all)
                                qr_rs_minamp_list.append(min_qrs_argmax)
                            elif min_qrs_argmin> 2* min_qrs_argmax and min_qrs_argmin>LOWER_THRESH_CODE:
                                peak_type_list.append('minimum')
                                peak_location_list.append(argmin_all)
                                qr_rs_minamp_list.append(min_qrs_argmin)
                            else :
                                peak_type_list.append('rejected')
                                # peak_location_list.append(int(np.floor((argmin_all+argmax_all)/2)))
                                peak_location_list.append(argmax_all)
                                qr_rs_minamp_list.append(min_qrs_argmax)
                        except:
                                peak_type_list.append('rejected')
                                # peak_location_list.append(int(np.floor((argmin_all+argmax_all)/2)))
                                peak_location_list.append(np.argmax(ecg_rpfilt[i:f]) + i)
                                qr_rs_minamp_list.append(0)
                        rpeaks += [np.argmax(ecg_rpfilt[i:f]) + i]
                    break
            else:
                cont = 0
    rpeaks = sorted(list(set(rpeaks)))
    uncorrected_rpeaks = np.array(rpeaks, dtype='int')
    
    ### CHANGED ###
    # correct R-peak locations
    
    # rpeaks = correct_rpeaks(data=filtered,
    rpeaks = correct_rpeaks(data=ecg,
                         rpeaks=rpeaks,
                         sampling_rate=sampling_rate,
                         tol=0.05)

    return (rpeaks,y2,nthfpluss,ecg_rpfilt,uncorrected_rpeaks,
            np.array(peak_type_list),np.array(peak_location_list),np.array(qr_rs_minamp_list) )

def extract_ECG_quality_modified(ECG, fs, rpeak, rpeak_mask,complete_flag):
    """
    This functions calculates signal quality for each RR-interval and average of them.
    
    Input Args:
    ----------
    ECG: ecg signal
    fs: sampling frequency 
    rpeak: rpeak location of the signal
    rpeak_mask: boolean mask value for each rpeak, indicating the acceptability
        of R-amplitude, QR-amplitude and RS-amplitude of each rpeak
    complete_flag: boolean mask value for each RR-interval , indicating whether 
        there are any missing values in that RR-interval or not 

    output:
    ----------
    perc_good_qual: average of rr-qualities 
    rr_quals: rr-qualities, binary (0 or 1 ) for each RR-interval
    
    """
    rr_quals = np.zeros(len(rpeak)-1)
    
    ECG_norm = norm_amp(ECG) #normalize amplitude
    dECG = abs(np.diff(ECG_norm)) #Derivative
    Bndry = int(fs * 0.1) #QRS boundary

    # V1.6
    MAX_RR_LENGTH = 5*fs   
    LONG_RR_THRESH = 2*fs
    STRIDE = int(fs*0.03)
    MAX_RR_SLOPE_THRESH = 2000
    ### CHANGED ###
    for ii in range(len(rpeak)-1):

        if (rpeak_mask[ii] and rpeak_mask[ii+1] and complete_flag[ii]):
            # 200 ms lower bound, comment the next part if lower bound is added
            if rpeak[ii+1]-Bndry <= rpeak[ii]+Bndry:
                # qual_cls[rpeak[ii]:rpeak[ii + 1]] = 0
                rr_quals[ii]=0
                continue
            ### CHANGED ###
            # elif rpeak[ii]-Bndry < 1 or rpeak[ii+1]+Bndry > len(dECG):
            #     qual_cls[rpeak[ii]:rpeak[ii + 1]] = 1
            #     continue
    
            # max_QRS_amp = max((dECG[rpeak[ii]+Bndry:rpeak[ii+1]-Bndry]))
            # max_right_amp = max((dECG[rpeak[ii+1]-Bndry:rpeak[ii+1]+Bndry]))
            # max_left_amp = max((dECG[rpeak[ii]-Bndry:rpeak[ii]+Bndry]))
            rr_length = rpeak[ii+1]-rpeak[ii]
            max_QRS_amp = max((dECG[rpeak[ii]+Bndry:rpeak[ii+1]-Bndry]))
            max_right_amp = max((dECG[rpeak[ii+1]-Bndry:rpeak[ii+1]+Bndry]))
            max_left_amp = max((dECG[max(0, rpeak[ii]-Bndry):rpeak[ii]+Bndry]))

            # RR = rpeak[ii+1] - rpeak[ii]
            # HR = 60 * fs / RR
            if rr_length>LONG_RR_THRESH :
                ECG_seg = ECG[rpeak[ii]:rpeak[ii+1]]
                dECG_new = (pd.Series(ECG_seg).diff(periods=STRIDE)+
                            pd.Series(ECG_seg).diff(periods=-STRIDE))
                dECG_new = abs(dECG_new)
                max_QRS_new  = max(dECG_new[2*Bndry:-2*Bndry])
                if (max_QRS_amp <= 0.5 * max_left_amp  
                    and max_QRS_amp <= 0.5 * max_right_amp
                    and rr_length < MAX_RR_LENGTH
                    and max_QRS_new < MAX_RR_SLOPE_THRESH
                    ):
                    rr_quals[ii]=1
                else:
                    rr_quals[ii]=0
            else:
                if (max_QRS_amp <= 0.5 * max_left_amp  
                    and max_QRS_amp <= 0.5 * max_right_amp
                    ):
                    rr_quals[ii]=1
                else:
                    # qual_cls[rpeak[ii]:rpeak[ii+1]] = 0
                    rr_quals[ii]=0
        else:
            rr_quals[ii]=0
    
    # perc_good_qual = np.mean(rr_quals)
    if len(rpeak)>=2:
        perc_good_qual = (np.sum(np.diff(rpeak)[rr_quals==1]))/len(ECG)
    else:
        perc_good_qual = 0

    # qual_cls = np.array(qual_cls)
    # perc_good_qual = (len(qual_cls[np.where(qual_cls == 1)])/len(qual_cls)) * 100
    
    return perc_good_qual,rr_quals


def get_parameters_dict(dataset, platform ):
    """
    This function creates the parameters needed for ECG processing 
    based on the dataset and platform.

        Input Args:
    -----------
    dataset: dataset of the ECG data, 'arr','txtitp',...
    platform: the platform in which HR is reported, 'app' or 'webportal'

    output:
    -----------
    final_params: dictionary of parameters
    """
    
    sampling_frequency_dict = {'aha':250, 'arr':360, 
                                'nst':360,'myant':320,
                                'pace':320, 'txtitp':320}
    channel_num_dict = {'aha':2, 'arr':2, 'nst':2, 
                        'myant':3,'pace':3,'txtitp':3}

    min_num_rr_dict = {'app':4, 'webportal':14}
    parameters_default = {
        'sampling_frequency': sampling_frequency_dict[dataset],

        'channel_num': channel_num_dict[dataset],
        'correct_threshold':150*sampling_frequency_dict[dataset]/1000,

        # segmentation parameters
        'segment_length': 10*sampling_frequency_dict[dataset],
        'pre_left_pad': 5*sampling_frequency_dict[dataset],
        'pre_right_pad': 0*sampling_frequency_dict[dataset],
        
        # app
        'preprocess_filter_flag': True,
        'preprocess_filter_type': 'lfilter',
        'pre_bandstop_0': 58,
        'pre_bandstop_1': 62,
        'pre_hpf': 0.5,  # default
        'pre_lpf': 30,  # default

        # rpeak detection filter parameters
        'rpeak_detection_filter_flag_hp': True,
        'rpeak_detection_filter_flag_lp': False,
        'rp_filter_type': 'lfilter',
        'rp_filter_hp': 10,  # default
        'rp_filter_lp': 35,  # default

        # myant inrange heart rate parameters
        'myant_inrange_flag': True,
        'myant_max_hr': 200,
        'myant_min_hr': 30,
        # myant inrange heart rate parameters
        'mit_inrange_flag': True,
        'mit_max_hr': 200,
        'mit_min_hr': 30,
        
    }

    parameters_app = {**parameters_default}
    parameters_webportal = {**parameters_default,
                             'segment_length': 30 * sampling_frequency_dict[dataset],
                            'pre_left_pad': 10 * sampling_frequency_dict[dataset],
                             'pre_right_pad': 10 * sampling_frequency_dict[dataset]}
    parameters_dict = {'app':parameters_app, 'webportal':parameters_webportal}
    final_params = {**parameters_dict[platform],
                    'min_num_rr':min_num_rr_dict[platform],
                    'min_rr_duration': parameters_dict[platform]['segment_length']/2,
                    }
    
    return final_params
########### Step1: find the id of the Nan samples
def get_interpolated(ECG):
    """
    This functions performs linear interpolation.
    If the first or last values of the signal are nans, the first
    or last non-nan value will be copied.

    Input Args:
    ----------
    ECG: ecg signal with missing values (nan)

    Output:
    ----------
    interpolated_ECG: linearly interpolated ecg signal
    """
    ECG_nans = np.isnan(ECG)
    ECG_nans_id = np.argwhere(ECG_nans)[:, 0]
    #############################################################################
    ########### Step2: fill nan samples using interpolation
    interpolated_ECG = ECG.copy()
    # to handle extrapolation of the first and last samples
    non_nan_id1 = np.argwhere(~ECG_nans)[:, 0]
    if np.size(non_nan_id1) > 0:
        ECG[0] = ECG[non_nan_id1[0]] if np.isnan(ECG[0]) else ECG[0]
        ECG[-1] = ECG[non_nan_id1[-1]] if np.isnan(ECG[-1]) else ECG[-1]
        interpolated_ECG[ECG_nans_id] = np.interp((ECG_nans_id),non_nan_id1 , ECG[non_nan_id1])
    return  interpolated_ECG
def mv_to_skiin(x):
    """
    This functions transforms mV ecg data to Skiin collected ECG 
    with the ADC formula of Skiin.

    Input Args:
    ----------
    x: ecg sample

    Output:
    ----------
    skiin ecg sample
    """
    return (x/(((2 * 2.4) / 3.5) * 1000)+0.5)*12800000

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
def get_hr_online_new(df_user, parameters_dict):  
    """
    This function calculates Myant HR Algorithm for labelled data and 
    compares results with the labelled and provides statistics.

    Input Args:
    -----------
    df_user:dictionary of user data,
        and it should contain values for these keys:
        -'ch1_ecg': list of ecg samples for channel 1 
        -'ch2_ecg': list of ecg samples for channel 2 
        -'ch3_ecg': list of ecg samples for channel 3 

    parameters_dict: dictionary of input parameters

    Outputs:
    ---------- 
    dictionary containing all calculated metrics.  
    """

    ecg_check_signal = df_user['ch1_ecg']
    segment_num = len(ecg_check_signal)//parameters_dict['segment_length']
    interval_segments = [(i*parameters_dict['segment_length'], 
                        (i+1)*parameters_dict['segment_length'])
                            for i in range(segment_num)]
    if type(df_user['ch3_ecg'])=='numpy.ndarray':
        channel_ids = ['ch1','ch2','ch3']
    else:
        channel_ids = ['ch1','ch2']
    if 'symbol' in df_user.keys():
        mit_samples = np.array(df_user['sample'])
        mit_symbol_segments = []
        mit_symbols = []
        mit_symbols = np.array(df_user['symbol'])
        mit_symbol_segments = [mit_symbols[(mit_samples >= segment_start_end[0]) &
                                        (mit_samples <= segment_start_end[1])] for segment_start_end in
                                        interval_segments]
        # mit_beat_samples = [mit_samples[x[0]:] for x in interval_segments]

        mit_beat_segments = [mit_samples[(mit_samples >= segment_start_end[0]) &
                                        (mit_samples <= segment_start_end[1])] for segment_start_end in
                                        interval_segments]
    ecg_raw_dict = {chx: [] for chx in channel_ids}
    ecg_filtered_dict = {chx: [] for chx in channel_ids}
    rpeak_dict = {chx: [] for chx in channel_ids}
    rpeak_raw_dict = {chx: [] for chx in channel_ids}
    nfthpluss_dict = {chx: [] for chx in channel_ids}
    uncorrected_rpeak_dict = {chx: [] for chx in channel_ids}
    y2_dict = {chx: [] for chx in channel_ids}
    ecg_rpfilt_dict = {chx: [] for chx in channel_ids}
    rr_quals_dict = {chx: [] for chx in channel_ids}
    perc_good_qual_dict = {chx: [] for chx in channel_ids}
    # ecg_interpolated_unpadded_dict =  {chx: [] for chx in channel_ids}

    chosen_channels = []
    chosen_rr_num = []
    chosen_myant_RR_intervals = []
    myant_HR_means = []
    # for _, segment_start_end in enumerate(interval_segments):
    # myant preprocessing
    segment_start_end = [0, len(df_user['ch1_ecg'])]
    for chx in channel_ids:
        ## replace 0 with Nan
        ##1.5 change
        if df_user['dataset']=='myant':
            ecg_signal = list(pd.Series(df_user[chx+'_ecg']).replace({0: np.nan}).values)
        else:
            ecg_signal = list(df_user[chx+'_ecg'])
        ecg_segment = ecg_signal[segment_start_end[0]:segment_start_end[1]]
        # calcualte right and left padding
        if segment_start_end[0] >= parameters_dict['pre_left_pad']:
            left_padding = ecg_signal[segment_start_end[0]-parameters_dict['pre_left_pad']:segment_start_end[0]]
        else:
            left_padding = parameters_dict['pre_left_pad']*[np.nan]
        if (len(ecg_signal)-segment_start_end[1]) >= parameters_dict['pre_right_pad']:
            right_padding = ecg_signal[segment_start_end[1]:
                                        segment_start_end[1]+parameters_dict['pre_right_pad']]
        else:
            # right_padding = ( ecg_signal[segment_start_end[1]:]+
            #                 (len(ecg_signal)-len(ecg_signal[segment_start_end[1]:]))*[np.nan] )
            right_padding = ( ecg_signal[segment_start_end[1]:]+
                            (parameters_dict['pre_right_pad']-
                                (len(ecg_signal)-segment_start_end[1]) )*[np.nan] )
        ecg_segment_padded = left_padding + ecg_segment + right_padding
        # interpolation
        ecg_segment_padded = get_interpolated(np.array(ecg_segment_padded))
    
        # preprocessing filter
        if parameters_dict['preprocess_filter_flag']:
            b_bs, a_bs = signal.butter(2, [parameters_dict['pre_bandstop_0']/(parameters_dict['sampling_frequency']/2),
                                            parameters_dict['pre_bandstop_1']/(parameters_dict['sampling_frequency']/2)],
                                        'bandstop')
            b_hp, a_hp = signal.butter(
                2, parameters_dict['pre_hpf']/(parameters_dict['sampling_frequency']/2), 'highpass')
            b_lp, a_lp = signal.butter(
                2, parameters_dict['pre_lpf']/(parameters_dict['sampling_frequency']/2), 'lowpass')

            if parameters_dict['preprocess_filter_type'] == 'lfilter':
                data_bsf = signal.lfilter(b_bs, a_bs, ecg_segment_padded)
                data_hpf = signal.lfilter(b_hp, a_hp, data_bsf)
                ecg_filtered = signal.lfilter(b_lp, a_lp, data_hpf)
            elif parameters_dict['preprocess_filter_type'] == 'filtfilt':
                data_bsf = signal.filtfilt(b_bs, a_bs, ecg_segment_padded)
                data_hpf = signal.filtfilt(b_hp, a_hp, data_bsf)
                ecg_filtered = signal.filtfilt(b_lp, a_lp, data_hpf)
        else:
            ecg_filtered = ecg_segment_padded

        if len(right_padding) == 0:
            ecg_filtered_unpadded = ecg_filtered[len(left_padding):]
        else:
            ecg_filtered_unpadded = ecg_filtered[len(left_padding):-len(right_padding)]

        ecg_raw_dict[chx].append(ecg_segment)
        ecg_filtered_dict[chx].append(ecg_filtered_unpadded)

        #####################################
        #####################################

        # ecg_interpolated_unpadded_dict[f'ch{ecg_channel_index}'].append(ecg_interpolated_unpadded)
        # ecg_filtered_unpadded = df_user['ecg_filtered_dict'][chx][segment_index]
        (_,y2,nthfpluss,ecg_rpfilt,uncorrected_rpeaks,
        peak_type_list,peak_location_list,qr_rs_minamp_list )= rpeak_detection_argmax(ecg_filtered_unpadded, parameters_dict['sampling_frequency'],
                                                        filter_flag_hp=parameters_dict['rpeak_detection_filter_flag_hp'],
                                                        filter_flag_lp=parameters_dict['rpeak_detection_filter_flag_lp'],
                                                        filter_type=parameters_dict['rp_filter_type'],
                                                        filter_parameters={
                                                            'rp_filter_lp': parameters_dict['rp_filter_lp'],
                                                            'rp_filter_hp': parameters_dict['rp_filter_hp']
                                                        } )
        myant_rpeaks = peak_location_list + segment_start_end[0]
        
        rpeak_dict[chx].append(myant_rpeaks)
        rpeak_raw_dict[chx].append(peak_location_list)
        nfthpluss_dict[chx].append(nthfpluss)
        uncorrected_rpeak_dict[chx].append(uncorrected_rpeaks)
        y2_dict[chx].append(y2)
        ecg_rpfilt_dict[chx].append(ecg_rpfilt)

        #####################################
        #####################################
        ecg_raw = ecg_segment
        # print(peak_location_list)
        amp_vector =( ecg_filtered_unpadded[peak_location_list] 
                        if len(peak_location_list)!=0 else np.array([]))
        amp_flag = (np.abs(amp_vector)<UPPER_THRESH_CODE)

        # complete_flag is True when there is no nan in 
        # original signal in the rr-interval
        # with a MISSING_BOUNDARY deviation for confidence 
        complete_flag = ([
                        not (True in 
                            np.isnan(np.array(ecg_raw[peak_location_list[x]-MISSING_BOUNDARY:
                                                peak_location_list[x+1]+MISSING_BOUNDARY])))
                        for x in range(len(peak_location_list)-1) 
                            ])
    
        # QR and RS amplitudes from filtered data
        # QRS flag checks if QR and RS amplitudes are greater than LOWER_THRESH_CODE: 0.1 mV
        # WL_QRS = int(WL_QRS_second* parameters_dict['sampling_frequency'])
        # QR_amp = np.array([ ( ecg_filtered_unpadded[rpeak]-
        #                     np.min(ecg_filtered_unpadded[max(rpeak-WL_QRS,0):rpeak]) ) if rpeak!=0 else 0
        #                     for rpeak in peak_location_list])
        # RS_amp = np.array([ ( ecg_filtered_unpadded[rpeak]-
        #                     np.min(ecg_filtered_unpadded[rpeak:rpeak+WL_QRS]) ) if rpeak!=parameters_dict['segment_length'] else 0 
        #                         for rpeak in peak_location_list
        #                             ])
                
        # QRS_amp_flag = np.min(QR_amp, RS_amp)>LOWER_THRESH_CODE
        # QRS_amp_flag = np.array( [min(x, y)>LOWER_THRESH_CODE for x,y in zip(QR_amp, RS_amp)])
        # peak_type_list,peak_location_list,qr_rs_minamp_list
        QRS_amp_flag = []
        for ii in range(len(peak_location_list)):
            if peak_type_list[ii]!='rejected':
                QRS_amp_flag.append(True)
            else:
                QRS_amp_flag.append(( qr_rs_minamp_list[ii]>LOWER_THRESH_CODE))

        QRS_amp_flag = np.array(QRS_amp_flag)
        ##1.5 change
        # compute duration of eligible R intervals before calling sigQual
        eligible_count = [(QRS_amp_flag[x] and QRS_amp_flag[x+1] and 
                                    amp_flag[x] and amp_flag[x+1] and
                                    complete_flag[x] ) 
                                for x in range(len(complete_flag))]
        eligible_durations = [(peak_location_list[x+1]-peak_location_list[x])
                              for x in range(len(complete_flag))
                              if (QRS_amp_flag[x] and QRS_amp_flag[x+1] and 
                                    amp_flag[x] and amp_flag[x+1] and
                                    complete_flag[x] )]
        ##1.5 change
        if (sum(eligible_durations)>=parameters_dict['min_rr_duration']
            and sum(eligible_count)>=parameters_dict['min_num_rr']):
        # if sum(eligible_count)>=1:

            # define rpeak mask as the AND of three flags 
            rpeak_mask =  amp_flag & QRS_amp_flag   
            # get rr_qualities from modified signal quality function 
            perc_good_qual,rr_quals = extract_ECG_quality_modified(np.array(ecg_filtered_unpadded), 
                                                        parameters_dict['sampling_frequency'], 
                                                        peak_location_list,
                                                        rpeak_mask,
                                                        complete_flag)
            rr_quals_dict[chx].append(rr_quals)
            perc_good_qual_dict[chx].append(perc_good_qual)
        else:
            rr_quals_dict[chx].append((len(peak_location_list)-1)*[0])
            perc_good_qual_dict[chx].append(0)

    for chx in channel_ids:
        got_desired = False
        rpeaks_vector_raw = rpeak_raw_dict[chx][-1]
        rr_quals = rr_quals_dict[chx][-1]

        len_rpeaks = len(rpeaks_vector_raw)

        ##1.5 change
        good_duration = sum([(rpeaks_vector_raw[x+1]-rpeaks_vector_raw[x])
                            for x in range(len(rpeaks_vector_raw)-1)
                            if (rr_quals[x]==1)])
        ##1.5 change
        if (good_duration < parameters_dict['min_rr_duration']
            or sum(rr_quals)<parameters_dict['min_num_rr']):
            got_desired = False
            continue
        # define good RR-intervals as the ones with rr_qual==1
        else:
            myant_RR_intervals = pd.Series([rpeaks_vector_raw[i+1]-rpeaks_vector_raw[i]
                                            for i in range(len_rpeaks-1)])
            myant_RR_intervals_good = [myant_RR_intervals[x] for x in range(len_rpeaks-1) if rr_quals[x]==1]
            
            # finding chosen channel and hr based on RR intervals
            chosen_rr_num.append(len(myant_RR_intervals_good))
            chosen_channels.append(int(chx[-1]))
            chosen_myant_RR_intervals.append(myant_RR_intervals_good)
            got_desired = True
            break

    if not got_desired:
        chosen_rr_num.append(np.nan)
        chosen_channels.append(np.nan)
        chosen_myant_RR_intervals.append([])

    # calculate myant HR
    if  (np.isnan(chosen_channels[-1])):
        myant_HR_mean = np.nan
    else:
        myant_HR_mean = 60/(np.mean(chosen_myant_RR_intervals[-1])
                            /parameters_dict['sampling_frequency'])
        
        # older method using average of instant HR
        # myant_HR_vector = 60/(pd.Series(chosen_myant_RR_intervals[-1])/parameters_dict['sampling_frequency'])
        # myant_HR_inrange = pd.Series([x for x in myant_HR_vector if ((x <= parameters_dict['myant_max_hr'])
        #                                                                 and (x >= parameters_dict['myant_min_hr']))])            
        
        # check if average HR is in-range 
        if parameters_dict['myant_inrange_flag']:
            myant_HR_mean = myant_HR_mean if(( myant_HR_mean<=parameters_dict['myant_max_hr'])&
                                                ( myant_HR_mean>=parameters_dict['myant_min_hr'])) else np.nan
        else:
            myant_HR_mean = myant_HR_mean

    myant_HR_means.append(myant_HR_mean)

    return {
            # 'ecg_raw_dict':ecg_raw_dict,
            'ecg_filtered_dict':ecg_filtered_dict,
            # 'ecg_interpolated_unpadded_dict':ecg_interpolated_unpadded_dict,
            'interval_segments':interval_segments,
            'rpeak_dict':rpeak_dict,
            'rpeak_raw_dict':rpeak_raw_dict,
            'uncorrected_rpeak_dict':uncorrected_rpeak_dict,
            'ecg_rpfilt_dict':ecg_rpfilt_dict,

            'rr_quals_dict':rr_quals_dict,
            'perc_good_qual_dict':perc_good_qual_dict,

            'chosen_channels': chosen_channels,
            'chosen_rr_num': chosen_rr_num,
            'chosen_myant_RR_intervals': chosen_myant_RR_intervals,
            'myant_HR_means': myant_HR_means,
            }

def get_aha_info(root_dir_aha, fs=250):
    """
    This function reads AHA data from the directory.

    Input Args:
    -----------
    root_dir_aha: root directory to AHA database.
    fs: sampling rate

    Output Args:
    -----------
    df_info: containing raw ecg and annotation info.

    """
  
    df_info = pd.DataFrame({})

    for user_txt in [x for x in os.listdir(root_dir_aha) if (x.endswith('.txt'))]:
        df_aha_dict = {}
        user_path = root_dir_aha +'/'+user_txt
        # only last 30 seconds is annotated
        df_record = (pd.read_csv(user_path, names=['ch1','ch2','annotation'])
                    .iloc[-30*60*fs:].reset_index(drop=True))
        
        df_aha_dict['fs'] = fs 
        df_aha_dict['dataset'] = 'aha' 
        df_aha_dict['subject_id'] = user_txt[:-4]

        nadropped = df_record['annotation'].dropna()
        df_aha_dict['symbol'] = [np.array(nadropped.loc[nadropped.apply(lambda x: 
                                    ((x!='U') & (x!=']') &(x!='[')) )])]
        df_aha_dict['sample'] = [np.array(nadropped.loc[nadropped.apply(lambda x: 
                                    ((x!='U') & (x!=']') &(x!='[')) )].index)]

        df_aha_dict['ch1_ecg'] = [np.array(df_record['ch1'])/1000] 
        df_aha_dict['ch2_ecg'] = [np.array(df_record['ch2'])/1000]
        df_aha_dict['arrhythmia_category'] = user_txt[0]
        df_aha_dict['dataset_series'] = user_txt[1]

        df_info = pd.concat([df_info, pd.DataFrame(df_aha_dict, index=[0])]
                            , axis=0, ignore_index=True)                           
    return df_info
def get_mit_info(root_dir, dataset_name):
    """
    This function reads MIT data from the directory.

    Input Args:
    -----------
    root_dir_aha: root directory to AHA database.
    fs: sampling rate
    """

    nonbeats = ["[","!","]","x","(",")","p","t","u","`","'",
                "^","|","~","+","s","T","*","D","=",'"',"@" ]
    df_list = []
    if dataset_name == 'nst':
        IDs = [x[:-4]
               for x in os.listdir(root_dir) if x.endswith('.dat') and x.startswith('1')]
    elif dataset_name == 'arr':
        MITBIH_ex = [102, 104, 107, 217, 110, 120, 204,
                     206, 211, 216, 218, 224, 225, 226, 227, 229]
        MITBIH_inc = list(range(100, 125)) + list(range(200, 235))
        IDs = [str(x) for x in MITBIH_inc if x not in MITBIH_ex]

    for subject_id in IDs:
        df_temp = pd.DataFrame({})

        subject_dir = root_dir+'/'+subject_id
        record = wfdb.rdrecord(subject_dir)
        annotation = wfdb.rdann(subject_dir, 'atr')
        ann_dict = annotation.__dict__
        record_dict = record.__dict__

        df_temp['fs'] = [ann_dict['fs']]
        df_temp['dataset'] = [dataset_name]
        df_temp['subject_id'] = [ann_dict['record_name']]
        df_temp['aux_note'] = [ann_dict['aux_note']]
        df_temp['subtype'] = [ann_dict['subtype']]

        mit_symbols = (ann_dict['symbol'])
        mit_samples = (ann_dict['sample'])
        mit_beat_symbols = pd.Series(mit_symbols).loc[np.array([not (x in (nonbeats)) for x in mit_symbols])]
        mit_beat_samples = pd.Series(mit_samples).loc[np.array([not (x in (nonbeats)) for x in mit_symbols])]
        df_temp['symbol'] = [mit_beat_symbols.values]
        df_temp['sample'] = [mit_beat_samples.values]

        num_channels = record_dict['n_sig']
        for i in range(num_channels):
            df_temp[f'ch{i+1}_ecg'] = [np.array([x[i] for x in record_dict['p_signal']])]
        df_list.append(df_temp)
    df_final = pd.concat(df_list, axis=0, ignore_index=True)
    return df_final
def get_rms(hr_myant, hr_mit):

    x, y = np.array(hr_myant), np.array(hr_mit)
    good_index = ~(np.isnan(x) | np.isnan(y))

    if good_index.sum() > 0:
        rms_bpm = np.sqrt(
            sum([((x-y))**2 for x, y in zip(x[good_index], y[good_index])])
            / len(y[good_index])
        )
        rms_percent = np.sqrt(
            sum([((x-y)/y)**2 for x, y in zip(x[good_index], y[good_index])])
            / len(y[good_index])
        )
    else:
        rms_bpm, rms_percent = np.nan, np.nan
        
    # number_discarded_segment = (np.isnan(x)).sum()
    number_discarded_segment = (np.isnan(x)).sum()-(np.isnan(x)&np.isnan(y)).sum()
    number_of_eligible_segments = (~np.isnan(y)).sum()
    return rms_bpm, rms_percent, number_discarded_segment,number_of_eligible_segments

def gross_average_hr(df_hr_metrics):

    df_report = pd.DataFrame({})
    # df_report['subject_id'] = df_hr_metrics['subject_id']
    for column in [
                    # 'missed_beats_percentage',
                   'Average RMSE [bpm]',
                    'Average RMSE [percent]',
                   'proportion_discarded_segments'
                   ]:
        df_report[f'Average {column}'] = [df_hr_metrics[column].mean()]

    df_report.rename({'Average Average RMSE [bpm]': 'Total Average RMSE [bpm]',
                      'Average Average RMSE [percent]': 'Total Average RMSE [percent]',
                    #   'Average missed_beats_percentage': 'Average Missed Beats Percentage',
                      'Average proportion_discarded_segments': 'Average Proportion of Discarded Segments'},
                     axis=1, inplace=True)

    for column in [
                    # 'total_beats',
                #    'missed_beats',
                   'number_discarded_segments', 'total_segments',
                   ]:
        df_report[f'Sum {column}'] = [
            df_hr_metrics.apply(lambda x: x[column], axis=1).sum()]

    # df_report['Gross Missed Beats Percentage'] = df_report['Sum missed_beats'] / \
    #     df_report['Sum total_beats']
    # df_report['Gross Percentage of Discarded Segment'] = 100* df_report['Sum number_discarded_segments'] / \
    #     df_report['Sum total_segments']

    mit_hr_list, myant_hr_list = [], []
    for mit_index in df_hr_metrics.index:
        mit_hr_list.extend(df_hr_metrics.loc[mit_index, 'mit_HR_means'])
        myant_hr_list.extend(df_hr_metrics.loc[mit_index, 'myant_HR_means'])
    
    (rms_bpm, rms_percent, 
    number_discarded_segment,number_of_eligible_segments) = get_rms(myant_hr_list, mit_hr_list)
    df_report['Gross RMSE [bpm]'] = [rms_bpm]
    df_report['Gross RMSE [percentage]'] = [100*rms_percent]
    df_report['Gross Proportion of Discarded Segments'] = [number_discarded_segment/number_of_eligible_segments]

    return df_report.loc[:, [
                            # 'subject_id',
                             'Total Average RMSE [bpm]', 'Total Average RMSE [percent]',
                             'Average Proportion of Discarded Segments',
                             'Gross RMSE [bpm]', 'Gross RMSE [percentage]', 
                             'Gross Proportion of Discarded Segments']]

def get_metrics_hr_online(df_user, parameters_dict):  
    """
    This function calculates Myant HR Algorithm for labelled data and 
    compares results with the labelled and provides statistics.

    Input Args:
    -----------
    df_user:dictionary of user data,
        and it should contain values for these keys:
        -'ch1_ecg': list of ecg samples for channel 1 
        -'ch2_ecg': list of ecg samples for channel 2 
        -'ch3_ecg': list of ecg samples for channel 3 
        -'sample': beat samples of the labelled data 

    parameters_dict: dictionary of input parameters

    Outputs:
    ---------- 
    dictionary containing all calculated metrics.  
    """

    ecg_check_signal = df_user['ch1_ecg']
    segment_num = len(ecg_check_signal)//parameters_dict['segment_length']
    interval_segments = [(i*parameters_dict['segment_length'], 
                        (i+1)*parameters_dict['segment_length'])
                            for i in range(segment_num)]
    channel_ids = [f'ch{i+1}' for i in range(parameters_dict['channel_num'])]
    mit_samples = np.array(df_user['sample'])
    mit_symbol_segments = []
    mit_symbols = []
    if 'symbol' in df_user.keys():
        mit_symbols = np.array(df_user['symbol'])
        mit_symbol_segments = [mit_symbols[(mit_samples >= segment_start_end[0]) &
                                        (mit_samples <= segment_start_end[1])] for segment_start_end in
                                        interval_segments]
    # mit_beat_samples = [mit_samples[x[0]:] for x in interval_segments]

    mit_beat_segments = [mit_samples[(mit_samples >= segment_start_end[0]) &
                                    (mit_samples <= segment_start_end[1])] for segment_start_end in
                                    interval_segments]
    ecg_raw_dict = {chx: [] for chx in channel_ids}
    ecg_filtered_dict = {chx: [] for chx in channel_ids}
    rpeak_dict = {chx: [] for chx in channel_ids}
    rpeak_raw_dict = {chx: [] for chx in channel_ids}
    nfthpluss_dict = {chx: [] for chx in channel_ids}
    uncorrected_rpeak_dict = {chx: [] for chx in channel_ids}
    y2_dict = {chx: [] for chx in channel_ids}
    ecg_rpfilt_dict = {chx: [] for chx in channel_ids}
    rr_quals_dict = {chx: [] for chx in channel_ids}
    perc_good_qual_dict = {chx: [] for chx in channel_ids}
    # ecg_interpolated_unpadded_dict =  {chx: [] for chx in channel_ids}

    chosen_channels = []
    chosen_rr_num = []
    chosen_myant_RR_intervals = []
    myant_HR_means = []
    mit_HR_means = []
        
    for segment_id, segment_start_end in enumerate(interval_segments):
        # myant preprocessing
        for chx in channel_ids:
            # ecg_signal = list(df_user[chx+'_ecg'])
            ##1.5 change
            if df_user['dataset']=='myant':
                ecg_signal = list(pd.Series(df_user[chx+'_ecg']).replace({0: np.nan}).values)
            else:
                ecg_signal = list(df_user[chx+'_ecg'])

                
            ecg_segment = ecg_signal[segment_start_end[0]:segment_start_end[1]]

            # calcualte right and left padding
            if segment_start_end[0] >= parameters_dict['pre_left_pad']:
                left_padding = ecg_signal[segment_start_end[0]-parameters_dict['pre_left_pad']:segment_start_end[0]]
            else:
                left_padding = parameters_dict['pre_left_pad']*[np.nan]
            if (len(ecg_signal)-segment_start_end[1]) >= parameters_dict['pre_right_pad']:
                right_padding = ecg_signal[segment_start_end[1]:
                                           segment_start_end[1]+parameters_dict['pre_right_pad']]
            else:
                # right_padding = ( ecg_signal[segment_start_end[1]:]+
                #                 (len(ecg_signal)-len(ecg_signal[segment_start_end[1]:]))*[np.nan] )
                right_padding = ( ecg_signal[segment_start_end[1]:]+
                                (parameters_dict['pre_right_pad']-
                                 (len(ecg_signal)-segment_start_end[1]) )*[np.nan] )

            ecg_segment_padded = left_padding + ecg_segment + right_padding
            
            # interpolation
            ecg_segment_padded = get_interpolated(np.array(ecg_segment_padded))
        
            # preprocessing filter
            if parameters_dict['preprocess_filter_flag']:
                b_bs, a_bs = signal.butter(2, [parameters_dict['pre_bandstop_0']/(parameters_dict['sampling_frequency']/2),
                                               parameters_dict['pre_bandstop_1']/(parameters_dict['sampling_frequency']/2)],
                                            'bandstop')
                b_hp, a_hp = signal.butter(
                    2, parameters_dict['pre_hpf']/(parameters_dict['sampling_frequency']/2), 'highpass')
                b_lp, a_lp = signal.butter(
                    2, parameters_dict['pre_lpf']/(parameters_dict['sampling_frequency']/2), 'lowpass')

                if parameters_dict['preprocess_filter_type'] == 'lfilter':
                    data_bsf = signal.lfilter(b_bs, a_bs, ecg_segment_padded)
                    data_hpf = signal.lfilter(b_hp, a_hp, data_bsf)
                    ecg_filtered = signal.lfilter(b_lp, a_lp, data_hpf)
                elif parameters_dict['preprocess_filter_type'] == 'filtfilt':
                    data_bsf = signal.filtfilt(b_bs, a_bs, ecg_segment_padded)
                    data_hpf = signal.filtfilt(b_hp, a_hp, data_bsf)
                    ecg_filtered = signal.filtfilt(b_lp, a_lp, data_hpf)
            else:
                ecg_filtered = ecg_segment_padded

            if len(right_padding) == 0:
                ecg_filtered_unpadded = ecg_filtered[len(left_padding):]
            else:
                ecg_filtered_unpadded = ecg_filtered[len(left_padding):-len(right_padding)]

            ecg_raw_dict[chx].append(ecg_segment)
            ecg_filtered_dict[chx].append(ecg_filtered_unpadded)

            #####################################
            #####################################

            # ecg_interpolated_unpadded_dict[f'ch{ecg_channel_index}'].append(ecg_interpolated_unpadded)
            # ecg_filtered_unpadded = df_user['ecg_filtered_dict'][chx][segment_index]
            (_,y2,nthfpluss,ecg_rpfilt,uncorrected_rpeaks,
            peak_type_list,peak_location_list,qr_rs_minamp_list )= rpeak_detection_argmax(ecg_filtered_unpadded, parameters_dict['sampling_frequency'],
                                                           filter_flag_hp=parameters_dict['rpeak_detection_filter_flag_hp'],
                                                           filter_flag_lp=parameters_dict['rpeak_detection_filter_flag_lp'],
                                                           filter_type=parameters_dict['rp_filter_type'],
                                                           filter_parameters={
                                                               'rp_filter_lp': parameters_dict['rp_filter_lp'],
                                                               'rp_filter_hp': parameters_dict['rp_filter_hp']
                                                            } )
            myant_rpeaks = peak_location_list + segment_start_end[0]
            
            rpeak_dict[chx].append(myant_rpeaks)
            rpeak_raw_dict[chx].append(peak_location_list)
            nfthpluss_dict[chx].append(nthfpluss)
            uncorrected_rpeak_dict[chx].append(uncorrected_rpeaks)
            y2_dict[chx].append(y2)
            ecg_rpfilt_dict[chx].append(ecg_rpfilt)

            #####################################
            #####################################
            ecg_raw = ecg_segment
            # print(peak_location_list)
            amp_vector =( ecg_filtered_unpadded[peak_location_list] 
                         if len(peak_location_list)!=0 else np.array([]))
            amp_flag = (np.abs(amp_vector)<UPPER_THRESH_CODE)

            # complete_flag is True when there is no nan in 
            # original signal in the rr-interval
            # with a MISSING_BOUNDARY deviation for confidence 
            complete_flag = ([
                            not (True in 
                                np.isnan(np.array(ecg_raw[peak_location_list[x]-MISSING_BOUNDARY:
                                                    peak_location_list[x+1]+MISSING_BOUNDARY])))
                            for x in range(len(peak_location_list)-1) 
                                ])
        
            # QR and RS amplitudes from filtered data
            # QRS flag checks if QR and RS amplitudes are greater than LOWER_THRESH_CODE: 0.1 mV
            # WL_QRS = int(WL_QRS_second* parameters_dict['sampling_frequency'])
            # QR_amp = np.array([ ( ecg_filtered_unpadded[rpeak]-
            #                     np.min(ecg_filtered_unpadded[max(rpeak-WL_QRS,0):rpeak]) ) if rpeak!=0 else 0
            #                     for rpeak in peak_location_list])
            # RS_amp = np.array([ ( ecg_filtered_unpadded[rpeak]-
            #                     np.min(ecg_filtered_unpadded[rpeak:rpeak+WL_QRS]) ) if rpeak!=parameters_dict['segment_length'] else 0 
            #                       for rpeak in peak_location_list
            #                            ])
                 
            # QRS_amp_flag = np.min(QR_amp, RS_amp)>LOWER_THRESH_CODE
            # QRS_amp_flag = np.array( [min(x, y)>LOWER_THRESH_CODE for x,y in zip(QR_amp, RS_amp)])
            # peak_type_list,peak_location_list,qr_rs_minamp_list
            QRS_amp_flag = []
            for ii in range(len(peak_location_list)):
                if peak_type_list[ii]!='rejected':
                    QRS_amp_flag.append(True)
                else:
                    QRS_amp_flag.append(( qr_rs_minamp_list[ii]>LOWER_THRESH_CODE))

            QRS_amp_flag = np.array(QRS_amp_flag)
            # compute number of eligible R intervals before calling sigQual
            eligible_count = [(QRS_amp_flag[x] and QRS_amp_flag[x+1] and 
                               amp_flag[x] and amp_flag[x+1] and
                               complete_flag[x] ) 
                         for x in range(len(complete_flag))]
            
            ##1.5 change
            eligible_durations = [(peak_location_list[x+1]-peak_location_list[x])
                              for x in range(len(complete_flag))
                              if (QRS_amp_flag[x] and QRS_amp_flag[x+1] and 
                                    amp_flag[x] and amp_flag[x+1] and
                                    complete_flag[x] )]
            ##1.5 change
            if (sum(eligible_durations)>=parameters_dict['min_rr_duration']
                and sum(eligible_count)>=parameters_dict['min_num_rr']):
            # if sum(eligible_count)>=1:

                # define rpeak mask as the AND of three flags 
                rpeak_mask =  amp_flag & QRS_amp_flag       
                # get rr_qualities from modified signal quality function 
                perc_good_qual,rr_quals = extract_ECG_quality_modified(np.array(ecg_filtered_unpadded), 
                                                            parameters_dict['sampling_frequency'], 
                                                            peak_location_list,
                                                            rpeak_mask,
                                                            complete_flag
                                                            )
                rr_quals_dict[chx].append(rr_quals)
                perc_good_qual_dict[chx].append(perc_good_qual)
            else:
                rr_quals_dict[chx].append((len(peak_location_list)-1)*[0])
                perc_good_qual_dict[chx].append(0)

        for chx in channel_ids:
            got_desired = False
            rpeaks_vector_raw = rpeak_raw_dict[chx][-1]
            rr_quals = rr_quals_dict[chx][-1]

            len_rpeaks = len(rpeaks_vector_raw)
            ##1.5 change
            good_duration = sum([(rpeaks_vector_raw[x+1]-rpeaks_vector_raw[x])
                              for x in range(len(rpeaks_vector_raw)-1)
                              if (rr_quals[x]==1)])
            ##1.5 change
            if (good_duration < parameters_dict['min_rr_duration']
                or sum(rr_quals)<parameters_dict['min_num_rr']):
                got_desired = False
                continue
            # define good RR-intervals as the ones with rr_qual==1
            else:
                myant_RR_intervals = pd.Series([rpeaks_vector_raw[i+1]-rpeaks_vector_raw[i]
                                                for i in range(len_rpeaks-1)])
                myant_RR_intervals_good = [myant_RR_intervals[x] for x in range(len_rpeaks-1) if rr_quals[x]==1]
                
                # finding chosen channel and hr based on RR intervals
                chosen_rr_num.append(len(myant_RR_intervals_good))
                chosen_channels.append(int(chx[-1]))
                chosen_myant_RR_intervals.append(myant_RR_intervals_good)
                got_desired = True
                break

        if not got_desired:
            chosen_rr_num.append(np.nan)
            chosen_channels.append(np.nan)
            chosen_myant_RR_intervals.append([])

        # calculate myant HR
        if  (np.isnan(chosen_channels[-1])):
            myant_HR_mean = np.nan
        else:
            myant_HR_mean = 60/(np.mean(chosen_myant_RR_intervals[-1])
                                /parameters_dict['sampling_frequency'])
            
            # older method using average of instant HR
            # myant_HR_vector = 60/(pd.Series(chosen_myant_RR_intervals[-1])/parameters_dict['sampling_frequency'])
            # myant_HR_inrange = pd.Series([x for x in myant_HR_vector if ((x <= parameters_dict['myant_max_hr'])
            #                                                                 and (x >= parameters_dict['myant_min_hr']))])            
            
            # check if average HR is in-range 
            if parameters_dict['myant_inrange_flag']:
                myant_HR_mean = myant_HR_mean if(( myant_HR_mean<=parameters_dict['myant_max_hr'])&
                                                    ( myant_HR_mean>=parameters_dict['myant_min_hr'])) else np.nan
            else:
                myant_HR_mean = myant_HR_mean

        myant_HR_means.append(myant_HR_mean)

        ###########################################
        ################ MIT HR ###############
        ###########################################
        mit_beat_segment = mit_beat_segments[segment_id]
        mit_rpeaks_segment_mod = mit_beat_segment+ segment_start_end[0]

        # calculate mit HR
        ##1.5 change
        if (df_user['platform']=='app') and (len(mit_beat_segment) < 5):
            mit_HR_mean = np.nan
        elif (df_user['platform']=='webportal') and (len(mit_beat_segment) < 15):
            mit_HR_mean = np.nan
        else:
            mit_RR_intervals = pd.Series([mit_beat_segment[i+1]-mit_beat_segment[i]
                                          for i in range(len(mit_beat_segment)-1)])
            mit_HR_mean = 60/(np.mean(mit_RR_intervals)/parameters_dict['sampling_frequency'])
            # mit_HR_vector = 60/(mit_RR_intervals/parameters_dict['sampling_frequency'])
            # mit_HR_inrange = pd.Series([x for x in mit_HR_vector if ((x <= parameters_dict['mit_max_hr'])
            #                                                          and (x >= parameters_dict['mit_min_hr']))])
            if parameters_dict['mit_inrange_flag']:
                mit_HR_mean = mit_HR_mean if(( mit_HR_mean<=parameters_dict['myant_max_hr'])&
                                                 ( mit_HR_mean>=parameters_dict['myant_min_hr'])) else np.nan
            else:
                mit_HR_mean = mit_HR_mean

        mit_HR_means.append(mit_HR_mean)
    (rms_bpm, rms_percent,
    number_discarded_segment,number_of_eligible_segments) = get_rms(myant_HR_means, mit_HR_means)
    return {
            # 'ecg_raw_dict':ecg_raw_dict,
            'ecg_filtered_dict':ecg_filtered_dict,
            # 'ecg_interpolated_unpadded_dict':ecg_interpolated_unpadded_dict,
            'interval_segments':interval_segments,
            'mit_beat_segments':mit_beat_segments,
            'mit_symbol_segments':mit_symbol_segments,

            'rpeak_dict':rpeak_dict,
            'rpeak_raw_dict':rpeak_raw_dict,
            'nfthpluss_dict':nfthpluss_dict,
            'uncorrected_rpeak_dict':uncorrected_rpeak_dict,
            'y2_dict':y2_dict,
            'ecg_rpfilt_dict':ecg_rpfilt_dict,

            'rr_quals_dict':rr_quals_dict,
            'perc_good_qual_dict':perc_good_qual_dict,

            'chosen_channels': chosen_channels,
            'chosen_rr_num': chosen_rr_num,
            'chosen_myant_RR_intervals': chosen_myant_RR_intervals,
            'myant_HR_means': myant_HR_means,
            'mit_HR_means':mit_HR_means,

            'Average RMSE [bpm]': rms_bpm,
            'Average RMSE [percent]': 100*rms_percent,
            'number_discarded_segments': number_discarded_segment,
            'total_segments': segment_num,
            'proportion_discarded_segments': number_discarded_segment/number_of_eligible_segments,
            }

def get_hr_myant_complete(df_user, parameters_dict, is_one_segment):  
    """
    This function calculates Myant HR Algorithm for labelled data and 
    compares results with the labelled and provides statistics.

    Input Args:
    -----------
    df_user:dictionary of user data,
        and it should contain values for these keys:
        -'ch1_ecg': list of ecg samples for channel 1 
        -'ch2_ecg': list of ecg samples for channel 2 
        -'ch3_ecg': list of ecg samples for channel 3 
        -'sample': beat samples of the labelled data 

    parameters_dict: dictionary of input parameters

    Outputs:
    ---------- 
    dictionary containing all calculated metrics.  
    """

    channel_ids = [f'ch{i+1}' for i in range(parameters_dict['channel_num'])]
    if df_user['dataset']!= 'myant':
        for chx in channel_ids:
            if df_user['dataset']=='holter':
                df_user[f"{chx}_ecg"] = (df_user[f"{chx}_ecg"])/1000

            df_user[f"{chx}_ecg"] = mv_to_skiin(df_user[f"{chx}_ecg"])
    ecg_check_signal = df_user['ch1_ecg']

    mit_symbol_segments = []
    mit_beat_segments = []
    mit_symbols = []
    if not is_one_segment:
        segment_num = len(ecg_check_signal)//parameters_dict['segment_length']
        interval_segments = [(i*parameters_dict['segment_length'], 
                            (i+1)*parameters_dict['segment_length'])
                                for i in range(segment_num)]
    else:
        segment_start_end = (0, len(df_user['ch1_ecg']))
        interval_segments = [segment_start_end]
    if 'symbol' in df_user.keys():
        mit_samples = np.array(df_user['sample'])
        mit_symbols = np.array(df_user['symbol'])
        mit_symbol_segments = [mit_symbols[(mit_samples >= segment_start_end[0]) &
                                        (mit_samples <= segment_start_end[1])] for segment_start_end in
                                        interval_segments]
    # mit_beat_samples = [mit_samples[x[0]:] for x in interval_segments]

        mit_beat_segments = [mit_samples[(mit_samples >= segment_start_end[0]) &
                                        (mit_samples <= segment_start_end[1])] for segment_start_end in
                                        interval_segments]
    ecg_raw_dict = {chx: [] for chx in channel_ids}
    ecg_filtered_dict = {chx: [] for chx in channel_ids}
    rpeak_dict = {chx: [] for chx in channel_ids}
    rpeak_raw_dict = {chx: [] for chx in channel_ids}
    nfthpluss_dict = {chx: [] for chx in channel_ids}
    uncorrected_rpeak_dict = {chx: [] for chx in channel_ids}
    y2_dict = {chx: [] for chx in channel_ids}
    ecg_rpfilt_dict = {chx: [] for chx in channel_ids}
    rr_quals_dict = {chx: [] for chx in channel_ids}
    qrs_amp_dict = {chx: [] for chx in channel_ids}
    qr_rs_minamp_dict = {chx: [] for chx in channel_ids}
    perc_good_qual_dict = {chx: [] for chx in channel_ids}
    # ecg_interpolated_unpadded_dict =  {chx: [] for chx in channel_ids}

    chosen_channels = []
    chosen_rr_num = []
    chosen_myant_RR_intervals = []
    myant_HR_means = []
    mit_HR_means = []
    for segment_id, segment_start_end in enumerate(interval_segments):
        # myant preprocessing
        for chx in channel_ids:
            # ecg_signal = list(df_user[chx+'_ecg'])
            ##1.5 change
            if df_user['dataset']=='myant':
                ecg_signal = list(pd.Series(df_user[chx+'_ecg']).replace({0: np.nan}).values)
            else:
                ecg_signal = list(df_user[chx+'_ecg'])
            ecg_segment = ecg_signal[segment_start_end[0]:segment_start_end[1]]

            # calcualte right and left padding
            if segment_start_end[0] >= parameters_dict['pre_left_pad']:
                left_padding = ecg_signal[segment_start_end[0]-parameters_dict['pre_left_pad']:segment_start_end[0]]
            else:
                left_padding = parameters_dict['pre_left_pad']*[np.nan]
            if (len(ecg_signal)-segment_start_end[1]) >= parameters_dict['pre_right_pad']:
                right_padding = ecg_signal[segment_start_end[1]:
                                           segment_start_end[1]+parameters_dict['pre_right_pad']]
            else:
                # right_padding = ( ecg_signal[segment_start_end[1]:]+
                #                 (len(ecg_signal)-len(ecg_signal[segment_start_end[1]:]))*[np.nan] )
                right_padding = ( ecg_signal[segment_start_end[1]:]+
                                (parameters_dict['pre_right_pad']-
                                 (len(ecg_signal)-segment_start_end[1]) )*[np.nan] )

            ecg_segment_padded = left_padding + ecg_segment + right_padding
            
            # interpolation
            ecg_segment_padded = get_interpolated(np.array(ecg_segment_padded))
        
            # preprocessing filter
            if parameters_dict['preprocess_filter_flag']:
                b_bs, a_bs = signal.butter(2, [parameters_dict['pre_bandstop_0']/(parameters_dict['sampling_frequency']/2),
                                               parameters_dict['pre_bandstop_1']/(parameters_dict['sampling_frequency']/2)],
                                            'bandstop')
                b_hp, a_hp = signal.butter(
                    2, parameters_dict['pre_hpf']/(parameters_dict['sampling_frequency']/2), 'highpass')
                b_lp, a_lp = signal.butter(
                    2, parameters_dict['pre_lpf']/(parameters_dict['sampling_frequency']/2), 'lowpass')

                if parameters_dict['preprocess_filter_type'] == 'lfilter':
                    data_bsf = signal.lfilter(b_bs, a_bs, ecg_segment_padded)
                    data_hpf = signal.lfilter(b_hp, a_hp, data_bsf)
                    ecg_filtered = signal.lfilter(b_lp, a_lp, data_hpf)
                elif parameters_dict['preprocess_filter_type'] == 'filtfilt':
                    data_bsf = signal.filtfilt(b_bs, a_bs, ecg_segment_padded)
                    data_hpf = signal.filtfilt(b_hp, a_hp, data_bsf)
                    ecg_filtered = signal.filtfilt(b_lp, a_lp, data_hpf)
            else:
                ecg_filtered = ecg_segment_padded

            if len(right_padding) == 0:
                ecg_filtered_unpadded = ecg_filtered[len(left_padding):]
            else:
                ecg_filtered_unpadded = ecg_filtered[len(left_padding):-len(right_padding)]

            ecg_raw_dict[chx].append(ecg_segment)
            ecg_filtered_dict[chx].append(ecg_filtered_unpadded)

            #####################################
            #####################################

            # ecg_interpolated_unpadded_dict[f'ch{ecg_channel_index}'].append(ecg_interpolated_unpadded)
            # ecg_filtered_unpadded = df_user['ecg_filtered_dict'][chx][segment_index]
            (_,y2,nthfpluss,ecg_rpfilt,uncorrected_rpeaks,
            peak_type_list,peak_location_list,qr_rs_minamp_list )= rpeak_detection_argmax(ecg_filtered_unpadded, parameters_dict['sampling_frequency'],
                                                           filter_flag_hp=parameters_dict['rpeak_detection_filter_flag_hp'],
                                                           filter_flag_lp=parameters_dict['rpeak_detection_filter_flag_lp'],
                                                           filter_type=parameters_dict['rp_filter_type'],
                                                           filter_parameters={
                                                               'rp_filter_lp': parameters_dict['rp_filter_lp'],
                                                               'rp_filter_hp': parameters_dict['rp_filter_hp']
                                                            } )
            myant_rpeaks = peak_location_list + segment_start_end[0]
            
            rpeak_dict[chx].append(myant_rpeaks)
            rpeak_raw_dict[chx].append(peak_location_list)
            nfthpluss_dict[chx].append(nthfpluss)
            uncorrected_rpeak_dict[chx].append(uncorrected_rpeaks)
            y2_dict[chx].append(y2)
            ecg_rpfilt_dict[chx].append(ecg_rpfilt)

            #####################################
            #####################################
            ecg_raw = ecg_segment
            # print(peak_location_list)
            amp_vector =( ecg_filtered_unpadded[peak_location_list] 
                         if len(peak_location_list)!=0 else np.array([]))
            amp_flag = (np.abs(amp_vector)<UPPER_THRESH_CODE)

            complete_flag = ([
                            not (True in 
                                np.isnan(np.array(ecg_raw[peak_location_list[x]-MISSING_BOUNDARY:
                                                    peak_location_list[x+1]+MISSING_BOUNDARY])))
                            for x in range(len(peak_location_list)-1) 
                                ])

            QRS_amp_flag = []
            for ii in range(len(peak_location_list)):
                if peak_type_list[ii]!='rejected':
                    QRS_amp_flag.append(True)
                else:
                    QRS_amp_flag.append(( qr_rs_minamp_list[ii]>LOWER_THRESH_CODE))

            QRS_amp_flag = np.array(QRS_amp_flag)
            # print(amp_flag)       
            # print(QRS_amp_flag)  
            if len(peak_location_list)>=1:     
                rpeak_mask =  amp_flag & QRS_amp_flag
                # get rr_qualities from modified signal quality function 
                perc_good_qual,rr_quals = extract_ECG_quality_modified(np.array(ecg_filtered_unpadded), 
                                                            parameters_dict['sampling_frequency'], 
                                                            peak_location_list,
                                                            rpeak_mask,
                                                            complete_flag
                                                            )
                rr_quals_dict[chx].append(rr_quals)
                qrs_amp_dict[chx].append(QRS_amp_flag)
                qr_rs_minamp_dict[chx].append(qr_rs_minamp_list)
                perc_good_qual_dict[chx].append(perc_good_qual)

            else:
                rr_quals_dict[chx].append([])
                qrs_amp_dict[chx].append([])
                qr_rs_minamp_dict[chx].append([])
                perc_good_qual_dict[chx].append(0)

        for chx in channel_ids:
            got_desired = False
            rpeaks_vector_raw = rpeak_raw_dict[chx][-1]
            rr_quals = rr_quals_dict[chx][-1]

            len_rpeaks = len(rpeaks_vector_raw)
            ##1.5 change
            good_duration = sum([(rpeaks_vector_raw[x+1]-rpeaks_vector_raw[x])
                              for x in range(len(rpeaks_vector_raw)-1)
                              if (rr_quals[x]==1)])
            ##1.5 change
            if (good_duration < parameters_dict['min_rr_duration']
                or sum(rr_quals)<parameters_dict['min_num_rr']):
                got_desired = False
                continue
            # define good RR-intervals as the ones with rr_qual==1
            else:
                myant_RR_intervals = pd.Series([rpeaks_vector_raw[i+1]-rpeaks_vector_raw[i]
                                                for i in range(len_rpeaks-1)])
                myant_RR_intervals_good = [myant_RR_intervals[x] for x in range(len_rpeaks-1) if rr_quals[x]==1]
                
                # finding chosen channel and hr based on RR intervals
                chosen_rr_num.append(len(myant_RR_intervals_good))
                chosen_channels.append(int(chx[-1]))
                chosen_myant_RR_intervals.append(myant_RR_intervals_good)
                got_desired = True
                break

        if not got_desired:
            chosen_rr_num.append(np.nan)
            chosen_channels.append(np.nan)
            chosen_myant_RR_intervals.append([])

        # calculate myant HR
        if  (np.isnan(chosen_channels[-1])):
            myant_HR_mean = np.nan
        else:
            myant_HR_mean = 60/(np.mean(chosen_myant_RR_intervals[-1])
                                /parameters_dict['sampling_frequency'])
            
            # older method using average of instant HR
            # myant_HR_vector = 60/(pd.Series(chosen_myant_RR_intervals[-1])/parameters_dict['sampling_frequency'])
            # myant_HR_inrange = pd.Series([x for x in myant_HR_vector if ((x <= parameters_dict['myant_max_hr'])
            #                                                                 and (x >= parameters_dict['myant_min_hr']))])            
            
            # check if average HR is in-range 
            if parameters_dict['myant_inrange_flag']:
                myant_HR_mean = myant_HR_mean if(( myant_HR_mean<=parameters_dict['myant_max_hr'])&
                                                    ( myant_HR_mean>=parameters_dict['myant_min_hr'])) else np.nan
            else:
                myant_HR_mean = myant_HR_mean

        myant_HR_means.append(myant_HR_mean)

        ###########################################
        ################ MIT HR ###############
        ###########################################
        if 'symbol' in df_user.keys():
            mit_beat_segment = mit_beat_segments[segment_id]
            # mit_rpeaks_segment_mod = mit_beat_segment+ segment_start_end[0]

            # calculate mit HR
            ##1.5 change
            if (df_user['platform']=='app') and (len(mit_beat_segment) < 5):
                mit_HR_mean = np.nan
            elif (df_user['platform']=='webportal') and (len(mit_beat_segment) < 15):
                mit_HR_mean = np.nan
            else:
                mit_RR_intervals = pd.Series([mit_beat_segment[i+1]-mit_beat_segment[i]
                                            for i in range(len(mit_beat_segment)-1)])
                mit_HR_mean = 60/(np.mean(mit_RR_intervals)/parameters_dict['sampling_frequency'])
                # mit_HR_vector = 60/(mit_RR_intervals/parameters_dict['sampling_frequency'])
                # mit_HR_inrange = pd.Series([x for x in mit_HR_vector if ((x <= parameters_dict['mit_max_hr'])
                #                                                          and (x >= parameters_dict['mit_min_hr']))])
                if parameters_dict['mit_inrange_flag']:
                    mit_HR_mean = mit_HR_mean if(( mit_HR_mean<=parameters_dict['myant_max_hr'])&
                                                    ( mit_HR_mean>=parameters_dict['myant_min_hr'])) else np.nan
                else:
                    mit_HR_mean = mit_HR_mean

            mit_HR_means.append(mit_HR_mean)
            (rms_bpm, rms_percent,
            number_discarded_segment,number_of_eligible_segments) = get_rms(myant_HR_means, mit_HR_means)
    # if is_one_segment:
    output_dict = {
            # 'ecg_raw_dict':ecg_raw_dict,
            'ecg_filtered_dict':ecg_filtered_dict,
            # 'ecg_interpolated_unpadded_dict':ecg_interpolated_unpadded_dict,
            'interval_segments':interval_segments,

            'rpeak_dict':rpeak_dict,
            'rpeak_raw_dict':rpeak_raw_dict,
            'nfthpluss_dict':nfthpluss_dict,
            'uncorrected_rpeak_dict':uncorrected_rpeak_dict,
            'y2_dict':y2_dict,
            'ecg_rpfilt_dict':ecg_rpfilt_dict,

            'rr_quals_dict':rr_quals_dict,
            'qrs_amp_dict':qrs_amp_dict,
            'qr_rs_minamp_dict':qr_rs_minamp_dict,
            'perc_good_qual_dict':perc_good_qual_dict,

            'chosen_channels': chosen_channels,
            'chosen_rr_num': chosen_rr_num,
            'chosen_myant_RR_intervals': chosen_myant_RR_intervals,
            'myant_HR_means': myant_HR_means,
    }
    if 'symbol' in df_user.keys():
        output_dict = {**output_dict, 
                **{
                'mit_beat_segments':mit_beat_segments,
                'mit_symbol_segments':mit_symbol_segments,
                'mit_HR_means':mit_HR_means,
                'Average RMSE [bpm]': rms_bpm,
                'Average RMSE [percent]': 100*rms_percent,
                'number_discarded_segments': number_discarded_segment,
                'total_segments': segment_num,
                'proportion_discarded_segments': number_discarded_segment/number_of_eligible_segments,
                }
                    }
    return output_dict
def get_hr_myant_met(df_user, 
                    parameters_dict,
                    len_ecg):

    channel_ids = [f'ch{i+1}' for i in range(parameters_dict['channel_num'])]
    # segment_num = len(ecg_check_signal)//parameters_dict['segment_length']
    SEGMENT_MET = parameters_dict['segment_length']
    interval_starts = np.arange(0, (len_ecg-SEGMENT_MET),320)
    interval_ends = interval_starts+SEGMENT_MET
    interval_segments = [(x,y) for x,y in zip(interval_starts,interval_ends)]

    chosen_channels = []
    chosen_rr_num = []
    chosen_myant_RR_intervals = []
    myant_HR_means = []
    mit_HR_means = []
    rpeaks_vector_all = df_user['rpeak_dict']
    rr_quals_all = df_user['rr_quals_dict']
    for _, segment_start_end in enumerate(interval_segments):
        for chx in channel_ids:
            try:
                rpeak_locations =  rpeaks_vector_all[chx][0] 
                rr_locations =  rr_quals_all[chx][0] 
                rr_st_idx = np.where((rpeak_locations>=segment_start_end[0]) &
                                     (rpeak_locations<=segment_start_end[1]))[0][0]
                rpeaks_vector_raw = rpeak_locations[(rpeak_locations>=segment_start_end[0]) &
                                                    (rpeak_locations<=segment_start_end[1])]
                rr_quals = rr_locations[rr_st_idx:rr_st_idx+len(rpeaks_vector_raw)]
                rpeaks_vector_raw = rpeaks_vector_raw - segment_start_end[0]
            except IndexError:
                got_desired = False 
                continue
            # rpeaks_vector_raw = rpeak_raw_dict[chx][-1]
            # rr_quals = rr_quals_dict[chx][-1]

            len_rpeaks = len(rpeaks_vector_raw)
            ##1.5 change
            good_duration = sum([(rpeaks_vector_raw[x+1]-rpeaks_vector_raw[x])
                              for x in range(len(rpeaks_vector_raw)-1)
                              if (rr_quals[x]==1)])
            ##1.5 change
            if (good_duration < parameters_dict['min_rr_duration']
                or sum(rr_quals)<parameters_dict['min_num_rr']):
                got_desired = False
                continue
            # define good RR-intervals as the ones with rr_qual==1
            else:
                myant_RR_intervals = pd.Series([rpeaks_vector_raw[i+1]-rpeaks_vector_raw[i]
                                                for i in range(len_rpeaks-1)])
                myant_RR_intervals_good = [myant_RR_intervals[x] for x 
                                           in range(len_rpeaks-1) if rr_quals[x]==1]
                
                # finding chosen channel and hr based on RR intervals
                chosen_rr_num.append(len(myant_RR_intervals_good))
                chosen_channels.append(int(chx[-1]))
                chosen_myant_RR_intervals.append(myant_RR_intervals_good)
                got_desired = True
                break

        if not got_desired:
            chosen_rr_num.append(np.nan)
            chosen_channels.append(np.nan)
            chosen_myant_RR_intervals.append([])

        # calculate myant HR
        if  (np.isnan(chosen_channels[-1])):
            myant_HR_mean = np.nan
        else:
            myant_HR_mean = 60/(np.mean(chosen_myant_RR_intervals[-1])
                                /parameters_dict['sampling_frequency'])
            if parameters_dict['myant_inrange_flag']:
                myant_HR_mean = myant_HR_mean if(( myant_HR_mean<=parameters_dict['myant_max_hr'])&
                                    ( myant_HR_mean>=parameters_dict['myant_min_hr'])) else np.nan
            else:
                myant_HR_mean = myant_HR_mean

        myant_HR_means.append(myant_HR_mean)

    # if is_one_segment:
    output_dict = {
            'interval_segments':interval_segments,
            'chosen_channels': chosen_channels,
            'chosen_rr_num': chosen_rr_num,
            'chosen_myant_RR_intervals': chosen_myant_RR_intervals,
            'myant_HR_means': myant_HR_means,
    }

    return output_dict

############# constant parameters ################

# # Global thresholds and initial values for modified rpeak detection 
MIN_Y2_THRESH = 10000
MAX_Y2_THRESH = 500000
REF_Y2_THRESH = 30000

lower_threshold_amp = 0.1
upper_threshold_amp = 30
# LOWER_THRESH_CODE = (lower_threshold_amp/(((2 * 2.4) / 3.5) * 1000)+0.5)*12800000-6.4*1e6
# UPPER_THRESH_CODE = (upper_threshold_amp/(((2 * 2.4) / 3.5) * 1000)+0.5)*12800000-6.4*1e6
LOWER_THRESH_CODE = mv_to_skiin(lower_threshold_amp)-6.4*1e6
UPPER_THRESH_CODE = mv_to_skiin(upper_threshold_amp)-6.4*1e6

# rpeak is located on the filtered signal
# and missing data is located on the original:
# missing boundary is the number of the samples 
# that we deviate from each rpeak location to look for
# missing data on the original signal ,
# Experimentally, 20 samples are good for this threshold 
MISSING_BOUNDARY = 20

# window length to each side of the rpeak to find q and s points  
WL_QRS_second = 0.05 
