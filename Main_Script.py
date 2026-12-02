'''Main Script of the project. All results are called from this .py. Datasets used to produce the final results correspond to the "Alt" datasets'''

#---CONTROL PANEL---
Alt_Data = 1

Evinos_SA_UA = 0
Evinos_Calibration = 1
Evinos_Operational = 0

Mornos_SA_UA = 0
Mornos_Calibration = 1
Mornos_Operational = 0

Boiot_Kif_SA_UA = 0
Boiot_Calibration = 1
Boiot_Operational = 0

#****LIBRARIES***
import pandas as pd
import numpy as np
import time as time
import platypus as pl
#---MY LIBRARIES---
import Misc_Functions as Misc
import Zygos as Zyg
import Old_Zygos as Old_Zyg
import Goal_Functions as GF
import Optim_Functions as OP
import Analysis_Functions as AN
import Grouping_Functions as GrF

#=======1)General-Initial Data======
Basins = ["Evinos","Mornos","Boiotikos Kifisos"]

Active_Parameter_Sets = {
        "4P": {'ε': 0, 'κ':1, 'K':1, 'H1':0, 'λ': 0,'μ':1,'H2':0,'ξ':1,'φ':0,'S0':1,'Y0':1},
        "5P": {'ε': 0, 'κ':1, 'K':1, 'H1':0, 'λ': 0,'μ':1,'H2':0,'ξ':1,'φ':1,'S0':1,'Y0':1},
        "6P": {'ε': 0, 'κ':1, 'K':1, 'H1':0, 'λ': 1,'μ':1,'H2':0,'ξ':1,'φ':1,'S0':1,'Y0':1},
        "7P": {'ε': 1, 'κ':1, 'K':1, 'H1':0, 'λ': 1,'μ':1,'H2':0,'ξ':1,'φ':1,'S0':1,'Y0':1},
        "8P": {'ε': 1, 'κ':1, 'K':1, 'H1':1, 'λ': 1,'μ':1,'H2':0,'ξ':1,'φ':1,'S0':1,'Y0':1},
        "9P": {'ε': 1, 'κ':1, 'K':1, 'H1':1, 'λ': 1,'μ':1,'H2':1,'ξ':1,'φ':1,'S0':1,'Y0':1}}

Initial_Param_Ranges = {
                'ε': ("uniform", (0.00001, 0.99999)),
                'κ': ("uniform", (0.00001, 0.99999)),
                'K': ("uniform", (50, 750)),
                "H1": ("uniform", (50, 750)),
                'λ': ("uniform", (0.00001, 0.99999)),
                'μ': ("uniform", (0.00001, 0.99999)),
                'H2': ("uniform", (50, 1500)),
                'ξ': ("uniform", (0.00001, 0.99999)),
                'φ': ("uniform", (0.00001, 0.99999)),
                'S0': ("uniform", (50, 750)),
                'Y0': ("uniform", (50, 1500)) }

Variables_SA_UA = ["Q", "SM", "ET"]
Variables_Mornos = ["SM", "ET"]
Parameter_Names = ['ε','κ','K','H1','λ','μ','H2','ξ','φ','S0','Y0']

#=======2)Loading Data======
#A)EVINOS
if Alt_Data:
    Raw_Data_Evinos = pd.read_csv(r"D:\Diplomatikh\Codebase_Data\Alt\Data_Evinos_Alt.csv") #Path used to save input datasets
    print(Raw_Data_Evinos)
    Input_TS_Evinos = np.array([Raw_Data_Evinos["P [mm/month]"],Raw_Data_Evinos["PET [mm/month]"]]) #1st Row: Precipitation, 2nd: PET, 
    Evaluation_TS_Evinos = np.array([Raw_Data_Evinos["Q [mm/month]"],Raw_Data_Evinos["Soil Tank [mm/month]"],Raw_Data_Evinos["ET [mm/month]"]]) #1st Row:  Runoff, 2nd: Soil Moisture, 3rd: Actual ET
    Time_Array_Evinos = np.array([Raw_Data_Evinos["Χρόνος"]])
    Ground_Tank_TS_Mornos = np.array([Raw_Data_Evinos["Ground Tank [mm/month]"]])
    #Parameter Dictionaries
    Default_Values_Evinos = [0.9, 0.2, 180, 145, 0.8, 0.1, 100, 0.05, 0.01, 230.315, 669.564]
    Default_Parameters_Evinos = {}
    for name, value in zip(Parameter_Names,Default_Values_Evinos):
        Default_Parameters_Evinos[name]=value

else:
    Raw_Data_Evinos = pd.read_csv(r"D:\Diplomatikh\Codebase_Data\Data_Evinos.csv") #Path used to save input datasets
    print(Raw_Data_Evinos)
    Input_TS_Evinos = np.array([Raw_Data_Evinos["P [mm/month]"],Raw_Data_Evinos["PET [mm/month]"]]) #1st Row: Precipitation, 2nd: PET, 
    Evaluation_TS_Evinos = np.array([Raw_Data_Evinos["Q [mm/month]"],Raw_Data_Evinos["Soil Tank [mm/month]"],Raw_Data_Evinos["ET [mm/month]"]]) #1st Row:  Runoff, 2nd: Soil Moisture, 3rd: Actual ET
    Time_Array_Evinos = np.array([Raw_Data_Evinos["Χρόνος"]])
    Ground_Tank_TS_Mornos = np.array([Raw_Data_Evinos["Ground Tank [mm/month]"]])
    #Parameter Dictionaries
    Default_Values_Evinos = [0.9, 0.2, 180, 145, 0.8, 0.1, 100, 0.05, 0.01, 230.315, 669.564]
    Default_Parameters_Evinos = {}
    for name, value in zip(Parameter_Names,Default_Values_Evinos):
        Default_Parameters_Evinos[name]=value

#B)MORNOS
if Alt_Data:
    Raw_Data_Mornos = pd.read_csv(r"D:\Diplomatikh\Codebase_Data\Alt\Data_Mornos_Alt.csv") #Path used to save input datasets
    print(Raw_Data_Mornos)
    Input_TS_Mornos = np.array([Raw_Data_Mornos["P [mm/month]"],Raw_Data_Mornos["PET [mm/month]"]]) #1st Row: Precipitation, 2nd: PET, 
    Evaluation_TS_Mornos = np.array([Raw_Data_Mornos["Q [mm/month]"],Raw_Data_Mornos["Soil Tank [mm/month]"],Raw_Data_Mornos["ET [mm/month]"]]) #1st Row:  Runoff, 2nd: Soil Moisture, 3rd: Actual ET
    Time_Array_Mornos = np.array([Raw_Data_Mornos["Χρόνος"]])
    Ground_Tank_TS_Mornos = np.array([Raw_Data_Mornos["Ground Tank [mm/month]"]])
    #Parameter Dictionaries
    Default_Values_Mornos = [0.9, 0.2, 180, 145, 0.8, 0.1, 100, 0.05, 0.01, 241.352, 657.783]
    Default_Parameters_Mornos = {}
    for name, value in zip(Parameter_Names,Default_Values_Mornos):
        Default_Parameters_Mornos[name]=value
else:
    Raw_Data_Mornos = pd.read_csv(r"D:\Diplomatikh\Codebase_Data\Data_Mornos.csv") #Path used to save input datasets
    print(Raw_Data_Mornos)
    Input_TS_Mornos = np.array([Raw_Data_Mornos["P [mm/month]"],Raw_Data_Mornos["PET [mm/month]"]]) #1st Row: Precipitation, 2nd: PET,  
    Evaluation_TS_Mornos = np.array([Raw_Data_Mornos["Q [mm/month]"],Raw_Data_Mornos["Soil Tank [mm/month]"],Raw_Data_Mornos["ET [mm/month]"]]) #1st Row:  Runoff, 2nd: Soil Moisture, 3rd: Actual ET
    Time_Array_Mornos = np.array([Raw_Data_Mornos["Χρόνος"]])
    Ground_Tank_TS_Mornos = np.array([Raw_Data_Mornos["Ground Tank [mm/month]"]])
    #Parameter Dictionaries
    Default_Values_Mornos = [0.9, 0.2, 180, 145, 0.8, 0.1, 100, 0.05, 0.01, 241.352, 657.783]
    Default_Parameters_Mornos = {}
    for name, value in zip(Parameter_Names,Default_Values_Mornos):
        Default_Parameters_Mornos[name]=value

#C)BOIOTIKOS KIFISOS
if Alt_Data:
    Raw_Data_BK = pd.read_csv(r"D:\Diplomatikh\Codebase_Data\Alt\Data_BK_Alt.csv") #Path used to save input datasets
    Raw_Data_BK = Raw_Data_BK[:228]
    print(Raw_Data_BK)
    Input_TS_BK = np.array([Raw_Data_BK["P [mm/month]"],Raw_Data_BK["PET [mm/month]"]]) #1st Row: Precipitation, 2nd: PET, 
    Evaluation_TS_BK = np.array([Raw_Data_BK["Q [mm/month]"],Raw_Data_BK["Soil Tank [mm/month]"],Raw_Data_BK["ET [mm/month]"]]) #1st Row:  Runoff, 2nd: Soil Moisture, 3rd: Actual ET
    Time_Array_BK = np.array([Raw_Data_BK["Χρόνος"]])
    Ground_Tank_TS_BK = np.array([Raw_Data_BK["Ground Tank [mm/month]"]])
    #Parameter Dictionaries
    Default_Values_BK = [0.9, 0.2, 180, 145, 0.8, 0.1, 100, 0.05, 0.01, 228.950, 508.105]
    Default_Parameters_BK = {}
    for name, value in zip(Parameter_Names,Default_Values_BK):
        Default_Parameters_BK[name]=value

else:
    Raw_Data_BK = pd.read_csv(r"D:\Diplomatikh\Codebase_Data\Data_BK.csv") #Path used to save input datasets
    Raw_Data_BK = Raw_Data_BK[:228]
    print(Raw_Data_BK)
    Input_TS_BK = np.array([Raw_Data_BK["P [mm/month]"],Raw_Data_BK["PET [mm/month]"]]) #1st Row: Precipitation, 2nd: PET, 
    Evaluation_TS_BK = np.array([Raw_Data_BK["Q [mm/month]"],Raw_Data_BK["Soil Tank [mm/month]"],Raw_Data_BK["ET [mm/month]"]]) #1st Row:  Runoff, 2nd: Soil Moisture, 3rd: Actual ET
    Ground_Tank_TS_BK = np.array([Raw_Data_BK["Ground Tank [mm/month]"]])
    #Parameter Dictionaries
    Default_Values_BK = [0.9, 0.2, 180, 145, 0.8, 0.1, 100, 0.05, 0.01, 306.298, 508.105]
    Default_Parameters_BK = {}
    for name, value in zip(Parameter_Names,Default_Values_BK):
        Default_Parameters_BK[name]=value

#=======3)Sensitivity Analysis-Uncertainty Analysis======
if Evinos_SA_UA:
    Evinos_SA_UA_Results = GrF.Group_SA_UA(Zyg.Zygos_Wrapper_Single_Objective,GF.KGE, Input_TS_Evinos, Evaluation_TS_Evinos, Initial_Param_Ranges,  Active_Parameter_Sets, Default_Parameters_Evinos, Variables_SA_UA, Basins[0], Time_Array_Evinos, Options = 0)
    print(Evinos_SA_UA_Results)

if Mornos_SA_UA:
    Mornos_SA_UA_Results = GrF.Group_SA_UA(Zyg.Zygos_Wrapper_Single_Objective,GF.KGE, Input_TS_Mornos, Evaluation_TS_Mornos, Initial_Param_Ranges,  Active_Parameter_Sets, Default_Parameters_Mornos, Variables_Mornos, Basins[1], Time_Array_Mornos, Options = 0)
    print(Mornos_SA_UA_Results)

if Boiot_Kif_SA_UA:
    BK_SA_UA_Results = GrF.Group_SA_UA(Zyg.Zygos_Wrapper_Single_Objective,GF.KGE, Input_TS_BK, Evaluation_TS_BK, Initial_Param_Ranges,  Active_Parameter_Sets, Default_Parameters_BK, Variables_SA_UA, Basins[2], Time_Array_BK, Options = 0)
    print(BK_SA_UA_Results)

#=======4)Calibration======
#A)General Data
Parameter_Spaces = {"Evinos":
                    {
            'ε': ("uniform", (0.048, 0.578)),
            'κ': ("uniform", (0.026, 0.578)),
            'K': ("uniform", (250.032, 720.089)),
            "H1": ("uniform", (50, 750)),
            'λ': ("uniform", (0.019, 0.247)),
            'μ': ("uniform", (0.018, 0.247)),
            'H2': ("uniform", (50, 1500)),
            'ξ': ("uniform", (0.049, 0.95)),
            'φ': ("uniform", (0.051, 0.947)),
            'S0': ("uniform", (50, 750)),
            'Y0': ("uniform", (50, 1500)) },

            "Mornos":
            {'ε': ("uniform", (0.00001, 0.99999)),
            'κ': ("uniform", (0.041, 0.723)),
            'K': ("uniform", (175.751, 716.486)),
            "H1": ("uniform", (50, 750)),
            'λ': ("uniform", (0.00001, 0.99999)),
            'μ': ("uniform", (0.03, 0.259)),
            'H2': ("uniform", (50, 1500)),
            'ξ': ("uniform", (0.049, 0.95)),
            'φ': ("uniform", (0.052, 0.723)),
            'S0': ("uniform", (50, 750)),
            'Y0': ("uniform", (50, 1500))},

            "Boiotikos Kifisos":
            {'ε': ("uniform", (0.00001, 0.99999)),
            'κ': ("uniform", (0.00001, 0.99999)),
            'K': ("uniform", (50, 750)),
            "H1": ("uniform", (50, 750)),
            'λ': ("uniform", (0.00001, 0.99999)),
            'μ': ("uniform", (0.00001, 0.99999)),
            'H2': ("uniform", (50, 1500)),
            'ξ': ("uniform", (0.00001, 0.99999)),
            'φ': ("uniform", (0.00001, 0.99999)),
            'S0': ("uniform", (50, 750)),
            'Y0': ("uniform", (50, 1500))}}

Wrapper_Functions = {"SO": Zyg.Zygos_Wrapper_Single_Objective, "MO": Zyg.Zygos_Wrapper_Multi_Objective}

Goal_Functions = {"Case1": [GF.KGE],
                "Case2": [GF.KGE],
                "Case3": [GF.KGE],
                "Case4": [GF.ubRMSE],
                "Case5": [GF.NRMSE],
                "Case6": [GF.Correlation_Coefficient],
                "Case7": [GF.KGE, GF.KGE],
                "Case8": [GF.ubRMSE, GF.NRMSE],
                "Case9": [GF.KGE, GF.Correlation_Coefficient],
                "Case10": [GF.ubRMSE, GF.Correlation_Coefficient]}

Variables = {"Case1": ["Q"],
            "Case2": ["SM"],
            "Case3": ["ET"],
            "Case4": ["SM"],
            "Case5": ["ET"],
            "Case6": ["ET"],
            "Case7": ["SM", "ET"],
            "Case8": ["SM", "ET"],
            "Case9": ["SM", "ET"],
            "Case10": ["SM", "ET"]}

Max_or_Min = {"Case1": [-1],
                    "Case2": [-1],
                    "Case3": [-1],
                    "Case4": [1],
                    "Case5": [1],
                    "Case6": [-1],
                    "Case7": [-1, -1],
                    "Case8": [1, 1],
                    "Case9": [-1, -1],
                    "Case10": [1, -1]}

ET_Ratios = {"Case1": [0],
            "Case2": [0],
            "Case3": [0],
            "Case4": [0],
            "Case5": [0],
            "Case6": [1],
            "Case7": [0, 0],
            "Case8": [0, 0],
            "Case9": [0, 1],
            "Case10": [0, 1]}

General_Options = {
"SO_Runs_per": 5, 
"MO_Runs_per": 5, 
"N_of_Selected_Solutions": 10 
}

#B)Calibration of the three Basins
if Evinos_Calibration:

    N_Param = len([x for x, y in Active_Parameter_Sets["7P"].items() if y ==1][:-2])
    Alternating_Evinos = [1,2]

    #ε-dominance values
    e_values_Evinos = {"Q": {"NSE": 0.001,"NSEsqrt": 0.001,"KGE": 0.014, "RMSE": 1,"ubRMSE":13.450,"NRMSE":0.028,"Correlation_Coefficient":0.05},
                    "SM": {"NSE": 0.001,"NSEsqrt": 0.001,"KGE": 0.014, "RMSE": 15,"ubRMSE":33.225,"NRMSE": 0.204,"Correlation_Coefficient":0.05},
                    "ET": {"NSE": 0.001,"NSEsqrt": 0.001,"KGE": 0.014, "RMSE": 20,"ubRMSE":9.715,"NRMSE":0.074,"Correlation_Coefficient":0.05},
                    "ET_R": {"NSE": 0.001,"NSEsqrt": 0.001,"KGE": 0.014, "RMSE": 10,"ubRMSE":0.047,"NRMSE":0.112,"Correlation_Coefficient":0.05}}

    Optim_Options_Evinos = {"SCE_UA": {
                    "Max_Evaluations": 150000,
                    "Number_of_Complexes": (2*N_Param)+1, # m = 2n +1
                    "kstop": 150, 
                    "Percent_Tolerance": 1e-8,
                    "peps": 1e-8,
                    "Max_Loops": 200000},

                    "e_NSGAII":
            {"ε_values": 0, 
            "Population_Size" : 50,
            "Iniaital_Pop_Generator": pl.RandomGenerator(),
            "Selector": pl.TournamentSelector(2),
            "Variator": pl.CompoundOperator(pl.SBX(0.9, 20), pl.PM(1/9, 20)),
            "Max_Evaluations": 500000,
            "Max_Connected_Runs": 2000, 
            "Delta_Improvement": 0.01, # Thresehold improvement percentage that leads to termination of the optimization proccess
            "Stagnant_Run_Tolerance": 20}}

    Evinos_Calibration = GrF.Group_Optim(Wrapper_Functions, Goal_Functions, Input_TS_Evinos, Evaluation_TS_Evinos, Parameter_Spaces["Evinos"], Active_Parameter_Sets["7P"], Default_Parameters_Evinos, Variables, Basins[0], Max_or_Min, Time_Array_Evinos, ET_Ratios, Alternating_Evinos, e_values_Evinos, Optim_Options_Evinos, General_Options)
    print("Evinos was Calibrated successfully")

if Mornos_Calibration:

    N_Param = len([x for x, y in Active_Parameter_Sets["5P"].items() if y ==1][:-2])
    Alternating_Mornos = [1,2]

    #ε-dominance values
    e_values_Mornos = {"Q": {"NSE": 0.001,"NSEsqrt": 0.001,"KGE": 0.014, "RMSE": 1,"ubRMSE":6.156,"NRMSE":0.037,"Correlation_Coefficient":0.05},
                    "SM": {"NSE": 0.001,"NSEsqrt": 0.001,"KGE": 0.014, "RMSE": 15,"ubRMSE":32.049,"NRMSE": 0.197,"Correlation_Coefficient":0.05},
                    "ET": {"NSE": 0.001,"NSEsqrt": 0.001,"KGE": 0.014, "RMSE": 20,"ubRMSE":9.639,"NRMSE":0.077,"Correlation_Coefficient":0.05},
                    "ET_R": {"NSE": 0.001,"NSEsqrt": 0.001,"KGE": 0.014, "RMSE": 10,"ubRMSE":0.053,"NRMSE":0.125,"Correlation_Coefficient":0.05}}

    Optim_Options_Mornos = {"SCE_UA": {
                    "Max_Evaluations": 150000,
                    "Number_of_Complexes": (2*N_Param)+1, # m = 2n +1
                    "kstop": 150, 
                    "Percent_Tolerance": 1e-16,
                    "peps": 1e-16,
                    "Max_Loops": 200000},

                    "e_NSGAII":
            {"ε_values": 0, 
            "Population_Size" : 50,
            "Iniaital_Pop_Generator": pl.RandomGenerator(),
            "Selector": pl.TournamentSelector(2),
            "Variator": pl.CompoundOperator(pl.SBX(0.9, 20), pl.PM(1/9, 20)),
            "Max_Evaluations": 500000,
            "Max_Connected_Runs": 2000, 
            "Delta_Improvement": 0.01, # Thresehold improvement percentage that leads to termination of the optimization proccess
            "Stagnant_Run_Tolerance": 20}}

    Mornos_Calibration = GrF.Group_Optim(Wrapper_Functions, Goal_Functions, Input_TS_Mornos, Evaluation_TS_Mornos, Parameter_Spaces["Mornos"], Active_Parameter_Sets["5P"], Default_Parameters_Mornos, Variables, Basins[1], Max_or_Min, Time_Array_Mornos, ET_Ratios, Alternating_Mornos, e_values_Mornos, Optim_Options_Mornos, General_Options)
    print("Mornos was Calibrated successfully")

if Boiot_Calibration:

    N_Param = len([x for x, y in Active_Parameter_Sets["9P"].items() if y ==1][:-2])
    Alternating_BK = [3,4]

    #ε-dominance values
    e_values_BK = {"Q": {"NSE": 0.001,"NSEsqrt": 0.001,"KGE": 0.014, "RMSE": 1,"ubRMSE":4.291,"NRMSE":0.034,"Correlation_Coefficient":0.05},
                    "SM": {"NSE": 0.001,"NSEsqrt": 0.001,"KGE": 0.014, "RMSE": 15,"ubRMSE":12.546,"NRMSE": 0.152,"Correlation_Coefficient":0.05},
                    "ET": {"NSE": 0.001,"NSEsqrt": 0.001,"KGE": 0.014, "RMSE": 20,"ubRMSE":5.903,"NRMSE":0.113,"Correlation_Coefficient":0.05},
                    "ET_R": {"NSE": 0.001,"NSEsqrt": 0.001,"KGE": 0.014, "RMSE": 10,"ubRMSE":0.058,"NRMSE":0.084,"Correlation_Coefficient":0.05}}

    Optim_Options_BK = {"SCE_UA": {
                    "Max_Evaluations": 150000,
                    "Number_of_Complexes": (2*N_Param)+1, # m = 2n +1
                    "kstop": 150, 
                    "Percent_Tolerance": 1e-16,
                    "peps": 1e-16,
                    "Max_Loops": 200000},

                    "e_NSGAII":
            {"ε_values": 0, 
            "Population_Size" : 50,
            "Iniaital_Pop_Generator": pl.RandomGenerator(),
            "Selector": pl.TournamentSelector(2),
            "Variator": pl.CompoundOperator(pl.SBX(0.9, 20), pl.PM(1/9, 20)),
            "Max_Evaluations": 500000,
            "Max_Connected_Runs": 2000, 
            "Delta_Improvement": 0.01, # Thresehold improvement percentage that leads to termination of the optimization proccess
            "Stagnant_Run_Tolerance": 20}}

    BK_Calibration = GrF.Group_Optim(Wrapper_Functions, Goal_Functions, Input_TS_BK, Evaluation_TS_BK, Parameter_Spaces["Boiotikos Kifisos"], Active_Parameter_Sets["9P"], Default_Parameters_BK, Variables, Basins[2], Max_or_Min, Time_Array_BK, ET_Ratios, Alternating_BK, e_values_BK, Optim_Options_BK, General_Options)
    print("Boiotikos Kifisos was Calibrated successfully")


