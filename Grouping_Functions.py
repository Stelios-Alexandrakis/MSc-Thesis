'''This .py contains functions that group functions of Optim_Functions and Analysis_Function so that these tasks can be performed in iteration.
    These Functions are designed to excecute Sensitivity Analysis, Uncertainty Analysis and Optimization for an one Basin (All Submodels) at one time'''

def Group_SA_UA(Wrapper_Function, Goal_Function, Input_TS, Evaluation_TS, Parameter_Ranges, Active_Parameters, Default_Parameters, Variables, Basin_Name, Time_Array, Options=0):
    '''Function that groups the excecution of Morris, eFAST, RSA and UA for all submodels of a basin in a Single-Objective Framework
    INPUTS: 1) Wrapper_Function = The Single-Objective Wrapper Function to be used in the analysis
            2) Goal_Function = The Goal Function to be used in the analysis (Only one used for sake of comparison)
            3) Input_TS = NumPy Array of the form | Precipitaion_TS/PET_TS/Irrigation_TS(Optional)
            4) Evaluation_TS = NumPy Array of the form | | Qobs_TS/SM_TS/ETA_TS
            5) Parameter_Range = A dictionary with the initial parameter ranges as values and the names as keys | {"ε", "Uniform", (LB,UB)}
            6) Active_Parameters = A dictionary with the number of parameterts of the submodels as the key and 0 and 1 as values | {"4P",{ε:0, κ:1} | 0=Inactive, 1=Active
            7) Default_Parameters = A dictionary containing all default parameter values(including initial conditions S0, Y0) | {"ε": 0.5, "κ": 0.2}
            8) Variables =  A list containing the strings of the variables that will be examined | ["Q", "SM", "ET"]
            9) Basin_Name = A raw string containing the name of the examined basin
            10)Time_Array = A NumPy Array of the dates used
            11)Options(OPTIONAL) = A dictionary containing the options for Morris,eFAST,RSA and UA of the form | {"Morris":{"Number_of_Trajectories": x1, "Number_of_Grid_Levels": x2, "Optimal_Trajectories": x3,  "Local_Optimization": True or False },}
    OUTPUTS:1) OUTPUTS of "Morris_SA", "eFAST_SA", "RSA_UA of the "Analysis_Functions.py
            2) SA_UA_Outputs = Dictionary with the methods names as keys and another dictionary as value | {"eFAST": {"paths":[], "indices":[]}}'''
 #===Libraries===
    #---Basic---
    import os as os
    import numpy as np 
    import pandas as pd
    import datetime as dt
    #---Own---
    import Analysis_Functions as AF

    #Assigining values to Options
    if Options == 0:
        Options = {
            "Morris":0,
            "eFAST":0,
            "RSA_UA":0
        }

    #Initialization of Main Loop
    Model_Types = ["4P", "5P", "6P", "7P", "8P", "9P"] #Variable holding keys for ddifferent types of submodels (4P=4 Parameters)

    #Storing of .csv paths
    Morris = []
    eFAST = []
    eFAST_Arrays = []
    Rsa_UA = []
    RSA_Bounds = []

    for i, var in enumerate(Variables):
        for j, type in enumerate(Model_Types):
            #Creation of subfixes
            Subfix_Base = f"{Basin_Name}_{type}_{var}_{Goal_Function.__name__}"
            Subfix_RSA_UA = f"RSA_UA_{Subfix_Base}"

            #1)Morris Sensitivity Analysis
            _morris_sample_path, _morris_result_path = AF.Morris_SA(Wrapper_Function, Goal_Function, Input_TS, Evaluation_TS, Parameter_Ranges, Active_Parameters[type], Default_Parameters, var, Subfix_Base, ET_Ratio =0 ,Options = Options["Morris"])
            Morris.append(_morris_sample_path)
            Morris.append(_morris_result_path)

            #2)eFAST Sensitivity Analysis
            _eFAST_ind, _eFAST_sample_path, _eFAST_ind_path = AF.eFAST_SA(Wrapper_Function, Goal_Function, Input_TS, Evaluation_TS, Parameter_Ranges, Active_Parameters[type], Default_Parameters, var, Subfix_Base, ET_Ratio =0 ,Options = Options["eFAST"])
            eFAST_Arrays.append(_eFAST_ind)
            eFAST.append(_eFAST_sample_path)
            eFAST.append(_eFAST_ind_path)

            #3)RSA and Uncertainty Analysis
            _bounds, _rsa_sample_path, _rsa_beh_path, _rsa_non_beh_path, _rsa_stats_path = AF.RSA_UA(Wrapper_Function, Goal_Function, Input_TS, Evaluation_TS, Time_Array, Parameter_Ranges, Active_Parameters[type], Default_Parameters, var, Subfix_RSA_UA, ET_Ratio =0 ,Options = Options["RSA_UA"]) 
            RSA_Bounds.append(_bounds)
            Rsa_UA.append(_rsa_sample_path)
            Rsa_UA.append(_rsa_beh_path)
            Rsa_UA.append(_rsa_non_beh_path)
            Rsa_UA.append(_rsa_stats_path)

    #Orginizing the results
    SA_UA_Outputs = {
        "Morris": {"paths":Morris},
        "eFAST": {"paths":eFAST, "indices": eFAST_Arrays},
        "RSA_UA":{"paths": Rsa_UA, "bounds":RSA_Bounds}
    }

    print(f"The sensitivity and uncertainty analysis was completed succesfully for {Basin_Name}")
    
    return SA_UA_Outputs

def Group_Optim(Wrapper_Functions, Goal_Functions, Input_TS, Evaluation_TS, Parameter_Ranges, Active_Parameters, Default_Parameters, Variables, Basin_Name, Max_or_Min, Time_Array, ET_Ratios, Alternating, e_values, Optim_Options=0, General_Options=0):
    '''Function that groups all the tasks needed of "SCE_UA" and "e_NSGAII" for this study. This function takes as input the model types, data and Goal Function/s to be used and export the data of the individual
    and of the total of the optimization runs in seperate .csv files. Single Objective Calibration Cases should precede Multi Objective Ones on all Inputs.
    INPUTS:     1) Wrapper_Functions = Dictionary that contains the two Wrapper Functions that were used | {"SO": Zygos_Wrapper_Single_Objective, "MO": Zygos_Wrapper_Multi_Objective} 
                2) Goal_Functions = Dictionary that contains lists of Goal Function as values for each calibration case | {"Case_1": KGE, "Case_2" : ubRMSE...}
                3) Input_TS = NumPy Array of the form | Precipitaion_TS/PET_TS/Irrigation_TS(Optional)
                4) Evaluation_TS = NumPy Array of the form | | Qobs_TS/SM_TS/ETA_TS
                5) Parameter_Ranges = A dictionary containing the finalized parameter ranges (after Sensitivity Analysis limitation) | {"ε", "Uniform", (LB,UB)}
                6) Active_Parameters = A dictionary with the number of parameterts of the submodels as the key and 0 and 1 as values | {"4P",{ε:0, κ:1} | 0=Inactive, 1=Active
                7) Default_Parameters = A dictionary containing all default parameter values(including initial conditions S0, Y0) | {"ε": 0.5, "κ": 0.2}
                8) Variables =  A Dictionary containing a list of variables for each calibration case | {"Case_1": "Q", "Case_2" : "SM"...}
                9) Basin_Name = A raw string containing the name of the examined basin
                10)Max_or_Min = Dictionary that contains lists of values that indicate Maximaziation or Minimization for each calibration case (-1 = Max, 1 = Min) | {"Case_1": [-1], "Case_2" : [-1]...}
                11)Time_Array = A NumPy Array of the dates used
                12)ET_Ratios = Dictionary that contains lists of values that if the ET_Ratio variable is to be used for each calibration case (0 = Not Used, 1 = Used) | {"Case_1": [0], "Case_2" : [0]...}
                13)Alternating = A list containing the numercial values that represent the way the split sample test is performed (Calibration-Validation) | (0 = Calibration on entire timeseries, 1 = Only of months of Odd Years, 2 = Only on months of Even Years, 3 = Only for the months of September-May of Odd Years, 4 = Only for the months of September-May of Even Years)
                14)e-values = A dictionary containing all possible ε-dominance values for the examined Basin  | {"Q": {"KGE": 0.01, "NRMSE": 0.05...}, "SM": {"KGE": 0.01, "NRMSE": 0.05...}} / Q -> SM -> ET - > ET_Ratios
                15)Optim_Options(OPTIONAL) = A dictionary containing the options for SCE_UA and e_NSGAII of the form | {"SCE_UA":{Optimization: x0, N_Complexes : x1, Generation_Convergence: x2, Relative_Improvement: x3, Absolute_Convergence: x4, Maximum_Evaluations: x5},"e_NSGAII":{"ε_values": Leave-Blank, "Population_Size" : x1,"Iniaital_Pop_Generator": x2, "Selector": x3, "Variator": x4, "Max_Evaluations": x5, "Max_Connected_Runs": x6, "Delta_Improvement": x7,  "Stagnant_Run_Tolerance": x8}}
                16)General_Options(OPTIONAL) = A dictionary containing some general options for the grouping of optimization runs | {"SO_Runs_per": x1, "MO_Runs_per": x2, "N_of_Selected_Solutions": x3}
        OUTPUTS:1) OUTPUTS of "SCE_UA", "e_NSGAII" of "Optim_Functions.py"
                2) SO_Best_Sol_{Case} = .csv files containing the best single objective optimization runs for each calibration case
                3) SO_Q_TS_{Case} = .csv files containing the Runoff(Q) TimeSeries of each of the best single objective optimization runs for each calibration case
                4) MO_Best_Sol_{Case} = .csv files containing all of the final archived solutions of all multi objective optimization runs for each calibration case
                5) MO_Q_TS_{Case} = .csv files containing the Runoff(Q) TimeSeries of each of the final archived solutions of all multi objective optimization runs for each calibration case
                6) MO_Archive_{Case} = .csv files containing the best solutions of the multi objective optimization runs for each calibration case through ε-dominance archiving'''
    
    #===Libraries===
    #---Basic---
    import os as os
    import numpy as np 
    import pandas as pd
    import datetime as dt
    import regex as re
    from platypus import Problem, Solution, EpsilonBoxArchive
    #---Own---
    import Optim_Functions as OP
    import Misc_Functions as Misc
    import Zygos as Zyg

    #1)Checking for General Options-Prepairing Optimization Options
    if Optim_Options == 0:
        Optim_Options = {
            "SCE_UA": 0,
            "e_NSGAII":0
        }
    else:pass

    Def_General_Options = {
        "SO_Runs_per": 10, #How many Single Objective Optimization runs are to be performed per value of the Alternating variable per Calibration Case
        "MO_Runs_per": 5, #How many Multi Objective Optimization runs are to be performed per value of the Alternating variable per Calibration Case
        "N_of_Selected_Solutions": 5 #The number of solutions to be selected per Single Objective Calibration Case based on Euclidian Distance
    }

    if General_Options == 0:
        Used_General_Options = Def_General_Options
    elif type(General_Options) == dict:
        Used_General_Options = Misc.Dictionary_Merge(Def_General_Options, General_Options)
    else: raise ValueError("The General Options dictionary is not defined properly, check function description")

    #2)Used functions
    def Extra_Tasks_SO(Database_Name, Wrapper_Function, Goal_Function, Input_TS, Evaluation_TS, Active_Parameters, Default_Parameters, Variable, Start_Index, N_of_Selected_Solutions, ET_Ratio, Alternating, Time_Array):
        '''This Function completes three tasks: 1)Takes all parameter values from the optimization .csv's and adds the columns oo Calibration GF Score, Validation GF Score, Alternating value and their corresponding Euclidian Distance from the ideal value
                                                2)Selects the best parameter vectors based on euclidian distance of the Calibration and Validation Goal Function Scores and exports them seperatly
                                                3)For the selected vectors of 2) runs the Zygos model and Groups together the full Total Runoff (Q) TimeSeries of each run'''
        
        Original_Data = pd.read_csv(Database_Name, encoding = "cp1253")
        Par_Only = Original_Data.filter(regex = r"^par")
        Parameter_Names = [x for x, y in Active_Parameters.items() if y ==1]
        Validation_Scores = [] #Help variable that holds every runs validation score as a list

        #Defining the opposite Alternating value that belongs to the validation period
        if Alternating == 0:
            Opp_Alt = 0
        elif Alternating == 1:
            Opp_Alt = 2
        elif Alternating == 2:
            Opp_Alt = 1
        elif Alternating == 3:
            Opp_Alt = 4
        elif Alternating == 4:
            Opp_Alt = 3
        else: raise ValueError("Alternating is defined incorrectly (correct values in [0, 4])")

        #Valdiation Loop
        for i, row in Par_Only.iterrows():
            vector = row.to_list()
            vector.append(Default_Parameters["S0"])
            vector.append(Default_Parameters["Y0"])
            Parameters = dict(zip(Parameter_Names,vector))
            _val_score = Wrapper_Function(Goal_Function, Input_TS, Evaluation_TS, Parameters, Active_Parameters, Default_Parameters, Variable, ET_Ratio, Opp_Alt, Time_Array)
            Validation_Scores.append(_val_score)

        #Making the calibration score column
        Calibration_Scores = []
        for row in Original_Data["simulation_0"]:
            Calibration_Scores.append(row)

        #Euclidian Distance Calculation
        def Eucl_Distance(Cal,Val,Goal_Function):
            GF_Name = Goal_Function.__name__
            if GF_Name == 'KGE' or GF_Name == 'NSE' or GF_Name == 'NSEsqrt' or GF_Name == 'Correlation_Coefficient':
                Ideal = 1
            else: Ideal = 0

            Euclid_Distance = np.sqrt(((Cal-Ideal)**2)+((Val-Ideal)**2)) # d = sqrt((x1-Ideal)^2+(x2-Ideal)^2)
            return Euclid_Distance
        
        Eucl_Distances = [] 
        for j, (Cal,Val) in enumerate(zip(Calibration_Scores,Validation_Scores)):
            _ed = Eucl_Distance(Cal,Val,Goal_Function)
            Eucl_Distances.append(_ed)

        #Making Alternating column/Index Column
        Alternating_Val = []
        Index_Col = []
        Run = Start_Index
        for k in range(0,len(Eucl_Distances)):
            Alternating_Val.append(Alternating)
            Index_Col.append(f"Run_{Run}")
            Run +=1

        #New Pandas Dataframe
        New_df = Original_Data
        New_df[f"{Goal_Function.__name__}_Calibration"] = Calibration_Scores
        New_df[f"{Goal_Function.__name__}_Validation"] = Validation_Scores
        New_df["Euclidian_Distance"] = Eucl_Distances
        New_df["Alternating"] = Alternating_Val
        New_df.index = Index_Col

        #Selection of the Best Runs
        Sort_df = New_df.sort_values("Euclidian_Distance")
        Best_df = Sort_df.head(N_of_Selected_Solutions)

        #Getting the Total Runoff TimeSeries of the Best_df solutions
        Best_Par = Best_df.filter(regex = r"^par")
        Best_Indexes = Best_Par.index.to_list()
        Best_Runoff_Runs = []
        for l, row in Best_Par.iterrows():
            vector = row.to_list()
            vector.append(Default_Parameters["S0"])
            vector.append(Default_Parameters["Y0"])
            Parameters = dict(zip(Parameter_Names,vector))
            Main_Flux, Secondary_Flux, Other_Flux = Zyg.Zygos(Input_TS, Parameters, Active_Parameters, Default_Parameters)
            Best_Runoff_Runs.append(Main_Flux[0])
        Runoff_Array = np.column_stack(Best_Runoff_Runs)
        Runoff_df = pd.DataFrame(Runoff_Array, columns = Best_Indexes)

        return New_df, Best_df, Runoff_df

    def Extra_Tasks_MO(Database_Name, Wrapper_Function, Goal_Function, Input_TS, Evaluation_TS, Active_Parameters, Default_Parameters, Variable, ET_Ratio, Alternating, Time_Array):
        '''This function completes the following task: 1) Calculates the the Goal Function Scores for each of the Archived Solution in the Validation dataset and adds it as a new column in a Pandas Dataframe'''

        print(Database_Name)
        Original_Data = pd.read_csv(Database_Name, encoding = "utf-8-sig").iloc[:,1:]
        Par_Only = Original_Data.iloc[:,:-2]
        Parameter_Names = [x for x, y in Active_Parameters.items() if y ==1]
        Validation_Scores = [] #Help variable that holds every runs validation score as a list

        #Defining the opposite Alternating value that belongs to the validation period
        if Alternating == 0:
            Opp_Alt = 0
        elif Alternating == 1:
            Opp_Alt = 2
        elif Alternating == 2:
            Opp_Alt = 1
        elif Alternating == 3:
            Opp_Alt = 4
        elif Alternating == 4:
            Opp_Alt = 3
        else: raise ValueError("Alternating is defined incorrectly (correct values in [0, 4])")

        #Valdiation Loop
        for i, row in Par_Only.iterrows():
            vector = row.to_list()
            vector.append(Default_Parameters["S0"])
            vector.append(Default_Parameters["Y0"])
            Parameters = dict(zip(Parameter_Names,vector))
            _val_score = Wrapper_Function(Goal_Function, Input_TS, Evaluation_TS, Parameters, Active_Parameters, Default_Parameters, Variable, ET_Ratio, Opp_Alt, Time_Array)
            Validation_Scores.append(_val_score)

        Validation_df = pd.DataFrame(Validation_Scores, columns = [f"{Goal_Function[0].__name__}_Validation_1", f"{Goal_Function[1].__name__}_Validation_2"])
        New_df = Original_Data
        Alt_Values = []
        for i in range(0,len(New_df)):
            Alt_Values.append(Alternating)
        New_df["Alternating"] = Alt_Values
        New_df[[f"{Goal_Function[0].__name__}_Validation_1", f"{Goal_Function[1].__name__}_Validation_2"]] = Validation_df[[f"{Goal_Function[0].__name__}_Validation_1", f"{Goal_Function[1].__name__}_Validation_2"]]

        return New_df

    def Find_e_values(e_values, Goal_Functions, Variables, et_r):
        '''This function matches the appropiate ε-dominance values for the active calibration case'''
        matched_e_values = []
        for i, (gf, var) in enumerate(zip(Goal_Functions, Variables)):
            if var == "Q":
                matched_e_values.append(e_values["Q"][gf.__name__])
            elif var == "SM":
                matched_e_values.append(e_values["SM"][gf.__name__])
            elif var == "ET" and et_r[i] == 1:
                matched_e_values.append(e_values["ET_R"][gf.__name__])
            elif var == "ET":
                matched_e_values.append(e_values["ET"][gf.__name__])
            else:
                raise ValueError("Variable is not defined correctly")

        return matched_e_values
        
    def e_Dom_Archive(Total_Array, Matched_e_values, Goal_Functions, Active_Parameters, Max_or_Min):
        '''This function takes the Total_Archive_Array created previously and reapplies ε-dominance archiving as to retain the final Paretto Front'''

        #Defining the Optimization Problem
        Parameter_Names = [x for x, y in Active_Parameters.items() if y ==1][:-2]
        Number_of_Objectives = len(Goal_Functions)
        _x1 = []
        for name, value in Active_Parameters.items():
            if value == 1:
                _x1.append(name)
            else:pass
        Optimization_Parameter_Names = _x1[:-2]
        Number_of_Parameters = len(Optimization_Parameter_Names)

        problem = Problem(Number_of_Parameters, Number_of_Objectives)

        #Defining the type of Optimization Problem
        if Max_or_Min[0] == -1 and Max_or_Min[1] == -1:
            problem.directions[:] = [Problem.MAXIMIZE, Problem.MAXIMIZE]
        elif Max_or_Min[0] == -1 and Max_or_Min[1] == 1:
            problem.directions[:] = [Problem.MAXIMIZE, Problem.MINIMIZE]
        elif Max_or_Min[0] == 1 and Max_or_Min[1] == -1:   
            problem.directions[:] = [Problem.MINIMIZE, Problem.MAXIMIZE]
        elif Max_or_Min[0] == 1 and Max_or_Min[1] == 1:   
            problem.directions[:] = [Problem.MINIMIZE, Problem.MINIMIZE]
        else:
            raise ValueError("Max_or_Min can only take values of 0 or 1")

        #Creation of the ε-dominance box archive
        archive = EpsilonBoxArchive((Matched_e_values))

        #Adding solutions to the archive
        for run, row in Total_Array.iterrows():
            sol = Solution(problem)
            sol.variables[:] = row[Parameter_Names].tolist()
            sol.objectives[:] = [row[f"{Goal_Functions[0].__name__}_1"], row[f"{Goal_Functions[1].__name__}_2"]]

            #Extra columns for each solution
            sol.run = run
            sol.alternating = row["Alternating"]
            sol.GF1_Validation = row[f"{Goal_Functions[0].__name__}_Validation_1"]
            sol.GF2_Validation = row[f"{Goal_Functions[1].__name__}_Validation_2"]
            archive.add(sol)

        #Creating the final df
        rows = []
        for solution in archive:
            _row = []
            for var in list(solution.variables):
                _row.append(var)
            _row.append(solution.objectives[0])
            _row.append(solution.objectives[1])  
            _row.append(solution.alternating)
            _row.append(solution.GF1_Validation)
            _row.append(solution.GF2_Validation)
            rows.append(_row)

        Columns = []
        for i in range(0, len(Parameter_Names)):
            Columns.append(Parameter_Names[i])
        Columns.append(f"{Goal_Functions[0].__name__}_1")
        Columns.append(f"{Goal_Functions[1].__name__}_2")
        Columns.append("Alternating")
        Columns.append(f"{Goal_Functions[0].__name__}_Validation_1")
        Columns.append(f"{Goal_Functions[1].__name__}_Validation_2")

        Last_Archive = pd.DataFrame(rows, columns = Columns)
        Last_Archive.index = [solution.run for solution in archive]

        return Last_Archive
 
    #3) Initializing Main Loop
    _so_cases = [] #Help variables that maps which calibration cases are actually Single Objective
    for val in list(Goal_Functions.values()):
        if len(val) == 1:
            _so_cases.append(1)
        else:
            _so_cases.append(2)

    Case_Names = list(Goal_Functions.keys())
    Start_Index = 1

    for i, (case, case_val) in enumerate(zip(Case_Names, _so_cases)):
        #4) Single Objective Optimization
        if case_val == 1:
            #Assigning values to variables
            gf = Goal_Functions[case][0]
            var = Variables[case][0]
            max_or_min = Max_or_Min[case][0]
            et_r = ET_Ratios[case][0]
                
            Best_Runs_List = [] #Lists that hold each individual pd.df of every run 
            Runoff_List = []

            for k in range(0, Used_General_Options["SO_Runs_per"]):
                Subfix = f"SO_{var}_{gf.__name__}_{k}_{Basin_Name}"
                _score, _opt, Database_Name = OP.SCE_UA(Wrapper_Functions["SO"], gf, Input_TS, Evaluation_TS, Parameter_Ranges, Active_Parameters, Default_Parameters, var, Subfix, max_or_min, Optim_Options["SCE_UA"], et_r, Alternating[0], Time_Array)
                All_Runs_Alt, Best_Runs_Alt, Runoff_Alt = Extra_Tasks_SO(Database_Name, Wrapper_Functions["SO"], gf, Input_TS, Evaluation_TS, Active_Parameters, Default_Parameters, var, Start_Index, Used_General_Options["N_of_Selected_Solutions"], et_r, Alternating[0], Time_Array )

                #Appending all pd.dfs
                Best_Runs_List.append(Best_Runs_Alt)
                Runoff_List.append(Runoff_Alt)
                #Saving the data to .csv
                Start_Index = len(All_Runs_Alt["Alternating"])+Start_Index
                #Paths & Names
                Path_Name = r"D:\Diplomatikh\Optimization\Grouped\All Data\SCE-UA" #Path used to store the .csv of each type of SCE-UA run
                Timestamp = str(dt.datetime.now()).replace(":","_")
                All_Runs_Alt_Name = f"All_Alt_{Subfix}_{Timestamp}.csv"
                Best_Runs_Alt_Name = f"Best_Alt_{Subfix}_{Timestamp}.csv"
                Q_Alt_Name = f"Runoff_Alt_{Subfix}_{Timestamp}.csv"

                All_Final_Alt_Path = os.path.join(Path_Name, All_Runs_Alt_Name)
                Best_Final_Alt_Path = os.path.join(Path_Name, Best_Runs_Alt_Name)
                Q_Final_Alt_Path = os.path.join(Path_Name, Q_Alt_Name)

                All_Runs_Alt.to_csv(All_Final_Alt_Path, encoding = "utf-8-sig")
                Best_Runs_Alt.to_csv(Best_Final_Alt_Path, encoding = "utf-8-sig")
                Runoff_Alt.to_csv(Q_Final_Alt_Path, encoding = "utf-8-sig")

            for k in range(0, Used_General_Options["SO_Runs_per"]):
                Subfix = f"SO_{var}_{gf.__name__}_{k}_{Basin_Name}_Opp"
                _score, _opt, Database_Name = OP.SCE_UA(Wrapper_Functions["SO"], gf, Input_TS, Evaluation_TS, Parameter_Ranges, Active_Parameters, Default_Parameters, var, Subfix, max_or_min, Optim_Options["SCE_UA"], et_r, Alternating[1], Time_Array)
                All_Runs_Opp, Best_Runs_Opp, Runoff_Opp = Extra_Tasks_SO(Database_Name, Wrapper_Functions["SO"], gf, Input_TS, Evaluation_TS, Active_Parameters, Default_Parameters, var, Start_Index, Used_General_Options["N_of_Selected_Solutions"], et_r, Alternating[1], Time_Array )

                #Appending all pd.dfs
                Best_Runs_List.append(Best_Runs_Opp)
                Runoff_List.append(Runoff_Opp)
                #Saving the data to .csv
                Start_Index = len(All_Runs_Opp["Alternating"])+Start_Index
                #Paths & Names
                Path_Name = r"D:\Diplomatikh\Optimization\Grouped\All Data\SCE-UA" #Path used to store the .csv of each type of SCE-UA run
                Timestamp = str(dt.datetime.now()).replace(":","_")
                All_Runs_Opp_Name = f"All_Opp_{Subfix}_{Timestamp}.csv"
                Best_Runs_Opp_Name = f"Best_Opp_{Subfix}_{Timestamp}.csv"
                Q_Opp_Name = f"Runoff_Opp_{Subfix}_{Timestamp}.csv"

                All_Final_Opp_Path = os.path.join(Path_Name, All_Runs_Opp_Name)
                Best_Final_Opp_Path = os.path.join(Path_Name, Best_Runs_Opp_Name)
                Q_Final_Opp_Path = os.path.join(Path_Name, Q_Opp_Name)

                All_Runs_Opp.to_csv(All_Final_Opp_Path, encoding = "utf-8-sig")
                Best_Runs_Opp.to_csv(Best_Final_Opp_Path, encoding = "utf-8-sig")
                Runoff_Opp.to_csv(Q_Final_Opp_Path, encoding = "utf-8-sig")

            #Saving/Exporting the total pd.df's
            Indexes = []
            for df in Best_Runs_List:
                for run in df.index.tolist():
                    Indexes.append(run)
            Total_Best_Runs = pd.concat(Best_Runs_List, ignore_index = True)
            Total_Best_Runs["Run"] = Indexes
            Total_Runoff = pd.concat(Runoff_List, axis = 1)
            Total_Runoff.columns = Indexes

            Totals_Path_Name = r"D:\Diplomatikh\Optimization\Grouped" #Path used to store the .csv of the final/classiefied runs (Candidate solutions)
            Total_Best_Name = f"Total_Best_{gf.__name__}_{var}_{Basin_Name}_{Timestamp}.csv"
            Total_Runoff_Name = f"Total_Q_{gf.__name__}_{var}_{Basin_Name}_{Timestamp}.csv"
            Final_Total_Best_Path = os.path.join(Totals_Path_Name, Total_Best_Name) 
            Final_Total_Runoff_Path = os.path.join(Totals_Path_Name, Total_Runoff_Name)

            #Exporting
            Total_Best_Runs.to_csv(Final_Total_Best_Path, encoding = "utf-8-sig")
            Total_Runoff.to_csv(Final_Total_Runoff_Path, encoding = "utf-8-sig")

        #5) Multi Objective Optimization
        else:
            Start_Index = 1
            #Assigning values to variables
            gf = Goal_Functions[case]
            var = Variables[case]
            max_or_min = Max_or_Min[case]
            et_r = ET_Ratios[case]

            #Main Loop
            All_Archives_List = [] #Variable that holds all of the final Archives of solution resulting from each individual run
            for k in range(0, Used_General_Options["MO_Runs_per"]):
                Subfix = f"MO_{var[0]}_{var[1]}_{gf[0].__name__}_{gf[1].__name__}_{k}_{Basin_Name}"
                if e_values !=0:
                    used_e = Find_e_values(e_values, gf, var, et_r)
                    Optim_Options["e_NSGAII"]["ε_values"] = used_e
                else: pass
                _opt, _gf, Final_Archive_Path, _arh_progress_path, _pop_path = OP.e_NSGAII(Wrapper_Functions["MO"], gf, Input_TS, Evaluation_TS, Parameter_Ranges, Active_Parameters, Default_Parameters, var, Subfix, max_or_min, et_r, Alternating[0], Time_Array, Optim_Options["e_NSGAII"])
                Val_Archive_Alt = Extra_Tasks_MO(Final_Archive_Path, Wrapper_Functions["MO"], gf, Input_TS, Evaluation_TS, Active_Parameters, Default_Parameters, var, et_r, Alternating[0], Time_Array)
                All_Archives_List.append(Val_Archive_Alt)

                #Paths & Name
                MO_Path_Name = r"D:\Diplomatikh\Optimization\Grouped\All Data\e_NSGAII" #Path used to store the .csv of each type of ε-NSGA II run
                Timestamp = str(dt.datetime.now()).replace(":","_")
                Val_Arch_Alt_Name = f"Val_Arch_Alt{Subfix}_{Timestamp}.csv"
                Val_Arch_Alt_Path = os.path.join(MO_Path_Name, Val_Arch_Alt_Name)
                Val_Archive_Alt.to_csv(Val_Arch_Alt_Path, encoding = "utf-8-sig")

            for k in range(0, Used_General_Options["MO_Runs_per"]):
                Subfix = f"MO_{var[0]}_{var[1]}_{gf[0].__name__}_{gf[1].__name__}_{k}_{Basin_Name}"
                _opt, _gf, Final_Archive_Path, _arh_progress_path, _pop_path = OP.e_NSGAII(Wrapper_Functions["MO"], gf, Input_TS, Evaluation_TS, Parameter_Ranges, Active_Parameters, Default_Parameters, var, Subfix, max_or_min, et_r, Alternating[1], Time_Array, Optim_Options["e_NSGAII"])
                Val_Archive_Opp = Extra_Tasks_MO(Final_Archive_Path, Wrapper_Functions["MO"], gf, Input_TS, Evaluation_TS, Active_Parameters, Default_Parameters, var, et_r, Alternating[1], Time_Array)
                All_Archives_List.append(Val_Archive_Opp)

                #Paths & Name
                MO_Path_Name = r"D:\Diplomatikh\Optimization\Grouped\All Data\e_NSGAII" #Path used to store the .csv of each type of ε-NSGA II run
                Timestamp = str(dt.datetime.now()).replace(":","_")
                Val_Arch_Opp_Name = f"Val_Arch_Opp{Subfix}_{Timestamp}.csv"
                Val_Arch_Opp_Path = os.path.join(MO_Path_Name, Val_Arch_Opp_Name)
                Val_Archive_Opp.to_csv(Val_Arch_Opp_Path, encoding = "utf-8-sig")

            #Saving/Exporting the total pd.df's
            Total_Archive = pd.concat(All_Archives_List, ignore_index = True)
            Total_Archive = Total_Archive [:]
            Index_List = []
            for l in range(1, len(Total_Archive)+1):
                _index = f"Run_{l}"
                Index_List.append(_index)
            Total_Archive.index = Index_List
            Total_Archive_Name = f"Total_Arch_{var[0]}_{var[1]}_{gf[0].__name__}_{gf[1].__name__}_{Basin_Name}_{Timestamp}.csv"
            Total_Arhcive_Path = os.path.join(Totals_Path_Name, Total_Archive_Name)
            Total_Archive.to_csv(Total_Arhcive_Path, encoding = "utf-8-sig")

            #Runoff pd_df
            Parameter_Names = [x for x, y in Active_Parameters.items() if y ==1][:-2]
            Best_Par = Total_Archive[Parameter_Names]
            Best_Indexes = Best_Par.index.to_list()
            Best_Runoff_Runs = []
            for l, row in Best_Par.iterrows():
                vector = row.to_list()
                Parameters = dict(zip(Parameter_Names,vector))
                Parameters["S0"] = Default_Parameters["S0"]
                Parameters["Y0"] = Default_Parameters["Y0"]
                Main_Flux, Secondary_Flux, Other_Flux = Zyg.Zygos(Input_TS, Parameters, Active_Parameters, Default_Parameters)
                Best_Runoff_Runs.append(Main_Flux[0])
            Runoff_Array = np.column_stack(Best_Runoff_Runs)
            Runoff_df_MO = pd.DataFrame(Runoff_Array, columns = Best_Indexes)
            Runoff_df_MO_name = f"Total_Q_MO_{var[0]}_{var[1]}_{gf[0].__name__}_{gf[1].__name__}_{Basin_Name}_{Timestamp}.csv"
            Runoff_df_MO_Path = os.path.join(Totals_Path_Name, Runoff_df_MO_name)
            Runoff_df_MO.to_csv(Runoff_df_MO_Path, encoding = "utf-8-sig")


            #Creating the final archive-Pareto Front
            Final_Archive = e_Dom_Archive(Total_Archive, used_e, gf, Active_Parameters, max_or_min)
            Final_Archive_Name = f"Final_Arch_{var[0]}_{var[1]}_{gf[0].__name__}_{gf[1].__name__}_{Basin_Name}_{Timestamp}.csv"
            Final_Archive_Path = os.path.join(Totals_Path_Name, Final_Archive_Name)
            Final_Archive.to_csv(Final_Archive_Path, encoding = "utf-8-sig")

    return None




            


    

