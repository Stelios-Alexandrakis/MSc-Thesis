'''This .py contains the functions used to perform the Uncertainty (UA) and Sensitivity Analysis (SA) using the the Morris, eFAST and RSA methods. The Latin Hypercibe Sampler was used for UA (LHA)'''

def Morris_SA(Wrapper_Function, Goal_Function, Input_TS, Evaluation_TS, Parameter_Ranges, Active_Parameters, Default_Parameters, Variable, Subfix, ET_Ratio = 0, Options = 0):
    '''Function that perfrorms a Sensitivity Analysis using the Morris method with the SALib library. Parameter sensitivity is estimated using the mean and standard deviation of the elementary effects produced by changes in the parameter values.
       INPUTS: 1) Wrapper_Funciton = The Single-Objective Wrapper Function to be used in the analysis
               2) Goal_Function = The Goal Function to be used in the analysis (Only one used for sake of comparison)
               3) Input_TS = NumPy Array of the form | Precipitaion_TS/PET_TS/Irrigation_TS(Optional)
               4) Evaluation_TS = NumPy Array of the form | | Qobs_TS/SM_TS/ETA_TS
               5) Parameter_Ranges = A dictionary with the initial parameter ranges as values and the names as keys | {"ε", "Uniform", (LB,UB)}
               6) Active_Parameters = A dictionary with the number of parameterts of the submodels as the key and 0 and 1 as values | {"4P",{ε:0, κ:1} | 0=Inactive, 1=Active
               7) Default_Parameters = A dictionary containing all default parameter values(including initial conditions S0, Y0) | {"ε": 0.5, "κ": 0.2}
               8) Variable = String that defines which variable is used for the optimization trial and/or analysis. |"Q"= Runoff, "SM" = Soil Moisture, "ET"= Actual Evapotranspiration
               9) Subfix = String to be used at the end of each .csv containing analysis results
               10) ET_Ratio (OPTIONAL) = If set to 1 then the ratio ETA/PET is calculated for observed and simulated using the "ET_Ratio" function from Misc_Functions.py. Set to 1 for calibrarion with ET_Ratio |1=Active, 0=Inactive
               11) Options (OPTIONAL) = Dictionary containing the options used for this method of the form:{"Number_of_Trajectories": x1, "Number_of_Grid_Levels": x2, "Optimal_Trajectories": x3,  "Local_Optimization": True or False }
       OUTPUTS:1) Samples_csv = .csv containing the Parameter Values and the Goal Function score of each trajectory step (sample)
               2) Results_csv = .csv containing the values of the μ*, CI(μ*), σ  statistical measires for each parameter
               3) Morris_plot = Scatter plot with μ* on the x-axis and σ on the y-axis for each active parameter
               4) Samples_Path = String that contains the path used to store the Samples_csv
               5) Results_Path = String that contains the path used to store the Results_csv'''
                
    #===LIBRARIES===
    #---Main---
    import os as os
    import numpy as np 
    import pandas as pd
    import datetime as dt
    from SALib.sample import morris as morris_sample
    from SALib.analyze import morris as morris_analyze
    import matplotlib.pyplot as plt
    #---My Libraries---
    import Misc_Functions as Misc
    import Zygos as Zyg
    import Goal_Functions as GF 

    #Main Script
    #1)Active Parameter Check-Basic Data
    Sens_Analysis_Parameter_Names = []
    for name, value in Active_Parameters.items():
        if value == 1:
            Sens_Analysis_Parameter_Names.append(name)
        else:pass
    N_Param = len([x for x in Sens_Analysis_Parameter_Names])
    Active_Parameter_Ranges = {} #Stores the parameter sampling bounds for the active parameters
    for name in Sens_Analysis_Parameter_Names:
        Active_Parameter_Ranges[name] = Parameter_Ranges[name]

    #2)Method Options Check
    Def_Options = {
        "Number_of_Trajectories": 100,
        "Number_of_Grid_Levels" : 8,
        "Optimal_Trajectories" : 40,
        "Local_Optimization": True,
        } #Use of local optimization for faster excucution of complex problems based on Ruano et al (2012)
    if Options == 0:
        Used_Options = Def_Options
    elif type(Options) == dict:
        Used_Options = Misc.Dictionary_Merge(Def_Options, Options)
    else: raise ValueError("Options dictionary is not formatted correctly, check function description")

    #3)Creation of the "Problem" dictionary | {"num_vars": x, "names" :[name_1, name_2], "bounds" : [[LB_1, HB_1], [LB_2, HB_2]]
    problem = {
        "num_vars": N_Param,
        "names": Sens_Analysis_Parameter_Names,
        "bounds": [list(x[1]) for x in list(Active_Parameter_Ranges.values())]}
    
    #4)Sampling
    Samples = morris_sample.sample(problem, N = Used_Options["Number_of_Trajectories"], num_levels = Used_Options["Number_of_Grid_Levels"], optimal_trajectories =  Used_Options["Optimal_Trajectories"], local_optimization = Used_Options["Local_Optimization"])
    _x1 = [] #Help variable that stores a list of dictionaries that contains the parameter values for each Sample
    for vector in Samples:
                _x1.append(dict(zip(Sens_Analysis_Parameter_Names, vector)))
    Sample_Array = np.array(_x1, dtype=object)
    
    #5)Sensitivity Analysis
    Outputs = [] #Variable that stores the values of the goal function of the wrapper for each sample
    for i, sample in enumerate(Sample_Array):
        Y = Wrapper_Function(Goal_Function, Input_TS, Evaluation_TS, sample, Active_Parameters, Default_Parameters, Variable, ET_Ratio)
        Outputs.append(Y)
   
    Outputs_array = np.array(Outputs, dtype = float)
    Morris_SA = morris_analyze.analyze(problem, Samples, Outputs_array, scaled = True, print_to_console = True, num_levels = Used_Options["Number_of_Grid_Levels"])

     
    #6)Results\ Exporting to .csv\ Plot creation
    #Merging data in a pd.df
    Database_Path = r"D:\Diplomatikh\Sensitivity_Analysis\Morris"  #Path used to store the .csv of the Morris SA method
    Timestamp = str(dt.datetime.now()).replace(":","_")
    File_Name_Samples = f"Morris_Samples_{Subfix}_{Timestamp}.csv"
    File_Name_Results = f"Morris_Results_{Subfix}_{Timestamp}.csv"
    Morris_Path_Samples = os.path.join(Database_Path, File_Name_Samples)
    Morris_Path_Results = os.path.join(Database_Path, File_Name_Results)
    #Samples
    Samples_df = pd.DataFrame(Samples, columns = Sens_Analysis_Parameter_Names)
    Samples_df[Goal_Function.__name__] = Outputs
    Samples_df.to_csv(Morris_Path_Samples, encoding = "utf-8-sig")
    #Statistical Measures
    mu_star = Morris_SA["mu_star"]
    mu_star_conf = Morris_SA["mu_star_conf"]
    sigma = Morris_SA["sigma"]
    Results_df =  pd.DataFrame({
        "Parameter":  Sens_Analysis_Parameter_Names,
        "mu_star": mu_star,
        "mu_star_conf": mu_star_conf,
        "sigma": sigma })
    #Export
    Results_df.to_csv(Morris_Path_Results, encoding = "utf-8-sig")
    #plot
    for i, name in enumerate(Sens_Analysis_Parameter_Names):
        plt.scatter(float(mu_star[i]), float(sigma[i]))
        plt.text(float(mu_star[i]), float(sigma[i]), name, fontsize=9, ha='left', va='bottom')

    plt.xlabel("μ* (Mean Absolute Elementary Effect)")
    plt.ylabel("σ (Standard Deviation of Elementary Effect)")
    plt.title(f"Morris Sensitivity Analysis | {Subfix}")
    plt.grid(True)
    Export_Path = r'D:\Diplomatikh\Sensitivity_Analysis\Morris\Graphs' #Path used to store the μ*-σ scatter plots
    plt.savefig(os.path.join(Export_Path, File_Name_Results.replace(".csv", ".png")))
    plt.close()

    return  Morris_Path_Samples, Morris_Path_Results

def eFAST_SA(Wrapper_Function, Goal_Function, Input_TS, Evaluation_TS, Parameter_Ranges, Active_Parameters, Default_Parameters, Variable, Subfix, ET_Ratio = 0, Options = 0):
    '''Function that perfrorms a Sensitivity Analysis using the Extended Fourier Amplitude Sensitivity Test based on Saltelli et al (1999) and Cukier et al (1973)
       INPUTS: 1) Wrapper_Funciton = The Single-Objective Wrapper Function to be used in the analysis
               2) Goal_Function = The Goal Function to be used in the analysis (Only one used for sake of comparison)
               3) Input_TS = NumPy Array of the form | Precipitaion_TS/PET_TS/Irrigation_TS(Optional)
               4) Evaluation_TS = NumPy Array of the form | | Qobs_TS/SM_TS/ETA_TS
               5) Parameter_Ranges = A dictionary with the initial parameter ranges as values and the names as keys | {"ε", "Uniform", (LB,UB)}
               6) Active_Parameters = A dictionary with the number of parameterts of the submodels as the key and 0 and 1 as values | {"4P",{ε:0, κ:1} | 0=Inactive, 1=Active
               7) Default_Parameters = A dictionary containing all default parameter values(including initial conditions S0, Y0) | {"ε": 0.5, "κ": 0.2}
               8) Variable = String that defines which variable is used for the optimization trial and/or analysis. |"Q"= Runoff, "SM" = Soil Moisture, "ET"= Actual Evapotranspiration
               9) Subfix = String to be used at the end of each .csv containing analysis results
               10) ET_Ratio (OPTIONAL) = If set to 1 then the ratio ETA/PET is calculated for observed and simulated using the "ET_Ratio" function from Misc_Functions.py. Set to 1 for calibrarion with ET_Ratio |1=Active, 0=Inactive
               11) Options (OPTIONAL) = Dictionary containing the options used for this method of the form:{"Number_of_Samples": x1, "Number_of_Harmonics": x2}
       OUTPUTS:1) Samples_csv =  .csv containing the Parameter Values and the Goal Function scores for each sampled parameter vector
               2) Indices_csv  = .csv containing the values of the Sobol' First and Total Order Sensitivity Indices (Sobol' 1993) for each parameter
               3) Indices_Array = NumPy array containing Sobol' First (1st Row) and Total Order (2nd Row) Sensitivity Indices (Sobol' 1993) for each parameter
               4) Samples_Path = String that contains the path used to store the Samples_csv
               5) Indices_Path = String that contains the path used to store the Indices_csv'''
                
    #===Libraries===
    #---Main---
    import os as os
    import numpy as np 
    import pandas as pd
    import datetime as dt
    from SALib.sample import fast_sampler as eFAST_sample
    from SALib.analyze import fast as eFAST_analyze
    #---My Libraries---
    import Misc_Functions as Misc
    import Zygos as Zyg
    import Goal_Functions as GF 

    #Main Script
    #1)Active Parameter Check-Basic Data
    Sens_Analysis_Parameter_Names = []
    for name, value in Active_Parameters.items():
        if value == 1:
            Sens_Analysis_Parameter_Names.append(name)
        else:pass
    N_Param = len([x for x in Sens_Analysis_Parameter_Names])
    Active_Parameter_Ranges = {} #Stores the parameter sampling bounds for the active parameters
    for name in Sens_Analysis_Parameter_Names:
        Active_Parameter_Ranges[name] = Parameter_Ranges[name]

    #2)Method Options Check
    N = (1+4*((4)**2)*(1+(N_Param-2)*2))*N_Param #Mara 2009 | N = (1+4M^2(1+(k-2)d))k
    Def_Options = {
        "Number_of_Samples": N,
        "Number_of_Harmonics" : 4} 
    if Options == 0:
        Used_Options = Def_Options
    elif type(Options) == dict:
        Used_Options = Misc.Dictionary_Merge(Def_Options, Options)
    else: raise ValueError("Options dictionary is not formatted correctly, check function description")

    #3)Creation of the "Problem" dictionary | {"num_vars": x, "names" :[name_1, name_2], "bounds" : [[LB_1, HB_1], [LB_2, HB_2]]
    problem = {
        "num_vars": N_Param,
        "names": Sens_Analysis_Parameter_Names,
        "bounds": [list(x[1]) for x in list(Active_Parameter_Ranges.values())]}
    
    #4)Sampling
    Samples = eFAST_sample.sample(problem, N = Used_Options["Number_of_Samples"], M = Used_Options["Number_of_Harmonics"])
    _x1 = [] #Help variable that stores a list of dictionaries that contains the parameter values for each Sample
    for vector in Samples:
        _x1.append(dict(zip(Sens_Analysis_Parameter_Names, vector)))
    Sample_Array = np.array(_x1, dtype=object)

    #5)Sensitivity Analysis
    Outputs = [] #Variable that stores the values of the goal function of the wrapper for each sample
    for sample in Sample_Array:
        Y = Wrapper_Function(Goal_Function, Input_TS, Evaluation_TS, sample, Active_Parameters, Default_Parameters, Variable, ET_Ratio)
        Outputs.append(Y)
    Outputs_array = np.array(Outputs, dtype = float)
    eFAST_SA = eFAST_analyze.analyze(problem, Outputs_array, M = Used_Options["Number_of_Harmonics"], print_to_console = True)

    #6)Results\ Exporting to .csv\ Plot creation
    #Merging data in a pd.df
    Database_Path = r"D:\Diplomatikh\Sensitivity_Analysis\eFAST" #Path used to store the .csv of the eFAST SA method
    Timestamp = str(dt.datetime.now()).replace(":","_")
    File_Name_Samples = f"eFAST_Samples_{Subfix}_{Timestamp}.csv"
    File_Name_Indices= f"eFAST_Indices_{Subfix}_{Timestamp}.csv"
    eFAST_Samples_Path = os.path.join(Database_Path, File_Name_Samples)
    eFAST_Indices_Path = os.path.join(Database_Path, File_Name_Indices)
    #Samples
    Samples_df = pd.DataFrame(Samples, columns = Sens_Analysis_Parameter_Names)
    Samples_df[Goal_Function.__name__] = Outputs
    Samples_df.to_csv(eFAST_Samples_Path, encoding = "utf-8-sig")
    #Total order (ST) and First order (S1) sensitivity indices:
    Indices_Column_Array = np.column_stack([eFAST_SA["S1"], eFAST_SA["ST"], eFAST_SA["S1_conf"], eFAST_SA["ST_conf"]])
    Indices_df = pd.DataFrame(Indices_Column_Array, columns = ["S1", "ST", "S1_conf", "ST_conf"], index = Sens_Analysis_Parameter_Names)
    Indices_df.to_csv(eFAST_Indices_Path, encoding = "utf-8-sig")
    Indices_Array = np.array([eFAST_SA["S1"], eFAST_SA["ST"], eFAST_SA["S1_conf"], eFAST_SA["ST_conf"]])

    return Indices_Array, eFAST_Samples_Path, eFAST_Indices_Path

def RSA_UA(Wrapper_Function, Goal_Function, Input_TS, Evaluation_TS, Time_Array, Parameter_Ranges, Active_Parameters, Default_Parameters, Variable, Subfix, ET_Ratio = 0, Options = 0):
    '''Function that performs a Sensitivity Analysis using the Regional Sensitivity Analysis method using a threshold goal function score similarly to the GLUE (Beven & Binley 1992) framework. The threshold used to differentiate between behavioral and non-behavioral solutions is calculated
      using the mean montly values and the selected Goal Function (Shen et al 2022). As a Sensitivity index the  Kolmogorov-Smirnov test (KS) is used (Kolmogorov (1933), Smirnov (1948). Hodges (1958)).
       INPUTS: 1) Wrapper_Funciton = The Single-Objective Wrapper Function to be used in the analysis
               2) Goal_Function = The Goal Function to be used in the analysis (Only one used for sake of comparison)
               3) Input_TS = NumPy Array of the form | Precipitaion_TS/PET_TS/Irrigation_TS(Optional)
               4) Evaluation_TS = NumPy Array of the form | | Qobs_TS/SM_TS/ETA_TS
               5) Time_Array = A NumPy Array of the dates used
               6) Parameter_Ranges = A dictionary with the initial parameter ranges as values and the names as keys | {"ε", "Uniform", (LB,UB)}
               7) Active_Parameters = A dictionary with the number of parameterts of the submodels as the key and 0 and 1 as values | {"4P",{ε:0, κ:1} | 0=Inactive, 1=Active
               8) Default_Parameters = A dictionary containing all default parameter values(including initial conditions S0, Y0) | {"ε": 0.5, "κ": 0.2}
               9) Variable = String that defines which variable is used for the optimization trial and/or analysis. |"Q"= Runoff, "SM" = Soil Moisture, "ET"= Actual Evapotranspiration
               10) Subfix = String to be used at the end of each .csv containing analysis results
               11) ET_Ratio (OPTIONAL) = If set to 1 then the ratio ETA/PET is calculated for observed and simulated using the "ET_Ratio" function from Misc_Functions.py. Set to 1 for calibrarion with ET_Ratio |1=Active, 0=Inactive
               12) Options (OPTIONAL) = Dictionary containing the options used for this method of the form:{"Number_of_Samples": x1}
       OUTPUTS:1) Samples_csv = .csv containing the values of all the parameter vectors sampled using the LHS and their correspnding goal function score/s
               2) Behavioural_csv = .csv containing the values of the parameter vectors and their corresponding goal functions for the Behavioral solutions
               3) Non_Behavioural_csv = .csv containing the values of the parameter vectors and their corresponding goal functions for the Non-Behavioral solutions
               4) Statistics_csv = .csv containing the values of the KS statistics for each parameter, their p-values and the threshold value
               5) Behavioural_Parameter_Bounds = Dictionary containiung the upper and lower bounds that resulted from the restriction of the feasible parameter space based only on Behavioral solutions
               7) Behavioural_Path = String that contains the path used to store the Behavioural_csv
               8) Non_Behavioural_Path = String that contains the path used to store the Non_Behavioural_csv'''
               
    
    #===Libraries===
    #---Main---
    import os as os
    import numpy as np 
    import pandas as pd
    import datetime as dt
    from SALib.sample import latin
    from scipy.stats import ks_2samp
    #---My Libraries---
    import Misc_Functions as Misc
    import Zygos as Zyg
    import Goal_Functions as GF 

    #Main Script
    #1)Active Parameter Check-Basic Data
    Sens_Analysis_Parameter_Names = []
    for name, value in Active_Parameters.items():
        if value == 1:
            Sens_Analysis_Parameter_Names.append(name)
        else:pass
    N_Param = len([x for x in Sens_Analysis_Parameter_Names])
    Active_Parameter_Ranges = {} #Stores the parameter sampling bounds for the active parameters
    for name in Sens_Analysis_Parameter_Names:
        Active_Parameter_Ranges[name] = Parameter_Ranges[name]

    #2)LHS Options Check
    N = 200000
    Def_Options = {
        "Number_of_Samples": N} 
    if Options == 0:
        Used_Options = Def_Options
    elif type(Options) == dict:
        Used_Options = Misc.Dictionary_Merge(Def_Options, Options)
    else: raise ValueError("Options dictionary is not formatted correctly, check function description")

    #3)Creation of the "Problem" dictionary | {"num_vars": x, "names" :[name_1, name_2], "bounds" : [[LB_1, HB_1], [LB_2, HB_2]]
    problem = {
        "num_vars": N_Param,
        "names": Sens_Analysis_Parameter_Names,
        "bounds": [list(x[1]) for x in list(Active_Parameter_Ranges.values())]}
    
    #4)Sampling
    Samples = latin.sample(problem, N = Used_Options["Number_of_Samples"])
    _x1 = [] #Help variable that stores a list of dictionaries that contains the parameter values for each Sample
    for vector in Samples:
        _x1.append(dict(zip(Sens_Analysis_Parameter_Names, vector)))
    Sample_Array = np.array(_x1, dtype=object)

    #5)Help Functions
    #A)Calculation of the Behavioral solution threshold
    def Ref_Value():
        #1)Selection of approriate TS
        if Variable == "Q":
            TimeSeries = Evaluation_TS[0]
        elif Variable == "SM":
            TimeSeries = Evaluation_TS[1]
        elif Variable == "ET" and ET_Ratio == 1:
            TimeSeries = Misc.ET_Ratio(Input_TS[1], Evaluation_TS[2])
        elif Variable == "ET":
            TimeSeries = Evaluation_TS[2]
        #2)Sorting TS into individual months
        #Creation of lists containing months and years
        Time = Time_Array
        Months = []
        Years = []
        for dates in Time[0]:
            _month = dates[:2]
            _month = _month.replace("/","")
            _month.strip()
            _year = dates[-4:]
            _year.strip()
            Months.append(_month)
            Years.append(_year)
        #Creation of a pd.df indexed by months and years
        TS_df = pd.DataFrame(TimeSeries, columns = ["Data"])
        TS_df["Months"] = Months
        TS_df["Years"] = Years
        TS_df = TS_df.pivot(index = "Years", columns = "Months", values = "Data")
        #3)Montly Mean Calculations
        Means = []
        for i in range(1,13):
            Means.append(TS_df[str(i)].mean())
        #4)Creation of the Mean Montly TS
        TS_length = len(TimeSeries)
        Final_TS = []
        while len(Final_TS) < TS_length:
            for i in Means:
                Final_TS.append(float(i))
        Final_Array = np.array(Final_TS)
        TimeSeries_Array = np.array(TimeSeries, dtype = np.float64)
        #5)Threshold Calculation
        Ref_Value = Goal_Function(TimeSeries, Final_Array)

        return Ref_Value
    

    #6)Outputs of parameter vectors
    Outputs = [] #Variable that stores the values of the goal function of the wrapper for each sample
    for sample in Sample_Array:
        Y = Wrapper_Function(Goal_Function, Input_TS, Evaluation_TS, sample, Active_Parameters, Default_Parameters, Variable, ET_Ratio)
        Outputs.append(Y)

    #7)Seperation of behavioural solutions
    Reference_Value = Ref_Value()
    #Dataframe of all samples
    Samples_df = pd.DataFrame(Samples, columns = Sens_Analysis_Parameter_Names)
    Samples_df[Goal_Function.__name__] = Outputs
    #Selection of Behavioural solutions
    Behavioural_df = Samples_df.query(f"{Goal_Function.__name__} >= @Reference_Value")
    Non_Behavioural_df = Samples_df.query(f"{Goal_Function.__name__} < @Reference_Value")
    #Parameter bounds based on behavioral solutions
    _x2 = [] #Help variable storing the tuples of the parameter bounds as a list
    if len(Behavioural_df)>0:
        for column in Behavioural_df.iloc[:,:-1]:
            _bounds = ("uniform",(min(Behavioural_df[column]), max(Behavioural_df[column])))
            _x2.append(_bounds)
        Behavioural_Parameter_Bounds = dict(zip(Sens_Analysis_Parameter_Names,_x2))
    else:
        Behavioural_Parameter_Bounds = {}

    #8)Sensitivity Analysis based on the KS Statistic
    ks_stats = []
    p_values = []
    for parameter in Sens_Analysis_Parameter_Names:
        _ks = [] #Help variable storing each individual KS statistic
        _p = [] #Help variable storing each individual p-value
        Behav_Param = np.array(Behavioural_df[parameter])
        Non_Behav_Param = np.array(Non_Behavioural_df[parameter])
        KS_Results = ks_2samp(Behav_Param, Non_Behav_Param)
        ks_stats.append([float(KS_Results[0])])
        p_values.append([float(KS_Results[1])])
    

    #Creation of Pandas Dataframe of the statistics
    Ref_Col = [Reference_Value] * len(Sens_Analysis_Parameter_Names)
    Statistics_df = pd.DataFrame(np.column_stack((ks_stats, p_values)), columns = ["KS Statistic", "p-value"], index = Sens_Analysis_Parameter_Names)
    Statistics_df[f"Thresehold {Goal_Function.__name__}"] = Ref_Col

    #9)Export
    Database_Path = r"D:\Diplomatikh\Sensitivity_Analysis\RSA_UA" #Path used to store the .csv of the RSA SA method and the UA results
    Timestamp = str(dt.datetime.now()).replace(":","_")
    #File Name
    File_Name_Samples = f"Samples_{Subfix}_{Timestamp}.csv"
    File_Name_Behavioural = f"Behavioural_{Subfix}_{Timestamp}.csv"
    File_Name_Non_Behavioural = f"Non_Behavioural_{Subfix}_{Timestamp}.csv"
    File_Name_Statistics = f"Statistics_{Subfix}_{Timestamp}.csv"
    #Path Name
    Samples_Path = os.path.join(Database_Path, File_Name_Samples)
    Behavioural_Path = os.path.join(Database_Path, File_Name_Behavioural)
    Non_Behavioural_Path = os.path.join(Database_Path, File_Name_Non_Behavioural)
    Statistics_path = os.path.join(Database_Path, File_Name_Statistics)
    Paths = [Samples_Path, Behavioural_Path, Non_Behavioural_Path, Statistics_path]
    dfs = [Samples_df, Behavioural_df, Non_Behavioural_df,  Statistics_df]
    for path, df in zip(Paths, dfs) :
        df.to_csv(path, encoding = "utf-8-sig")
 
    return Behavioural_Parameter_Bounds, Samples_Path, Behavioural_Path, Non_Behavioural_Path, Statistics_path