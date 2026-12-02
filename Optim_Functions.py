'''This .py contains the optimization algorithms SCE-UA(Single-Objective) and ε-NSGAII(Multi-Objective) as functions. For the former the formulation of the SPOTPY library is used, whereas for the latter the platypus libraty is used, respectively'''

def SCE_UA(Wrapper_Function, Goal_Function, Input_TS, Evaluation_TS, Parameter_Ranges, Active_Parameters, Default_Parameters, Variable, Subfix, Max_or_Min = -1, Options=0, ET_Ratio=0, Alternating=0, Time_Array=0, Test_Mode=0):
    '''Function containing the Single-Objective optimization algorithm Shuffled Complex Evolution-University of Arizona
       INPUTS: 1) Wrapper_Function = The Single-Objective Wrapper Function to be used in the calibration trial
               2) Goal_Function = The Goal Function to be used in the calibration trial
               3) Input_TS = NumPy Array of the form | Precipitaion_TS/PET_TS/Irrigation_TS(Optional)
               4) Evaluation_TS = NumPy Array of the form | | Qobs_TS/SM_TS/ETA_TS
               5) Parameter_Ranges = A dictionary with the initial parameter ranges as values and the names as keys | {"ε", "Uniform", (LB,UB)}
               6) Active_Parameters = A dictionary with the number of parameterts of the submodels as the key and 0 and 1 as values | {"4P",{ε:0, κ:1} | 0=Inactive, 1=Active
               7) Default_Parameters = A dictionary containing all default parameter values(including initial conditions S0, Y0) | {"ε": 0.5, "κ": 0.2}
               8) Variable = String that defines which variable is used for the optimization trial and/or analysis. |"Q"= Runoff, "SM" = Soil Moisture, "ET"= Actual Evapotranspiration
               9) Subfix = String to be used at the end of each .csv containing optimization run results
               10) Max_or_Min = Scalar that controls if the optimization problem is one of maximization or minimization | -1 = Maximization , 1 = Minimization
               11) Options (OPTIONAL) = Dictionary containing the options of the SCE-UA algorithm expressed as: {Optimization: x0, N_Complexes : x1, Generation_Convergence: x2, Relative_Improvement: x3, Absolute_Convergence: x4, Maximum_Evaluations: x5}
               12) ET_Ratio (OPTIONAL) = Dictionary that contains lists of values that if the ET_Ratio variable is to be used for each calibration case (0 = Not Used, 1 = Used) | {"Case_1": [0], "Case_2" : [0]...}
               13) Alternating (OPTIONAL) = Variable that defines the way that data is splitted in Calibration and Validation periods for the Split Sample Test | 0 = Calibration with the entire TS, 1 = Calibration using only months from odd years, 2 = Calibration using only months from even years , 3 = Calibration using only wet months (September-May) from odd years, 4 = Calibration using only wet months (September-May) from even years
               14) Time_Array (OPTIONAL) = NumPy Array contating the dates of the TS
               15) Test_Mode(OPTIONAL) = Scalar, that if set to 1 then all other inputs are ignored and the default testing problem suite runs. Else, the algorithm is configured for an actual calibration trial
        OUTPUTS:1) Goal_Function_Score = Scalar of the selected goal function score
                2) Optimal_Parameters = Dictionary containing the same keys as the Active_Parameters dictionary, but with the calibrated parameter values
                3) Progress csv =  .csv file containing the progress during the calibration run
                4) Database_Name = String with the exact path that the Progress csv is stored at'''
    #===LIBRARIES===
    #---Main---
    import os as os
    import numpy as np 
    import spotpy as sp
    import datetime as dt
    #---My Libraries---
    import Misc_Functions as Misc
    import Zygos as Zyg
    import Goal_Functions as GF


    if Test_Mode == 0:
        #1)Optimization options check
        Goal_Func_Name = Goal_Function.__name__
        _x1 = []
        for name, value in Active_Parameters.items():
            if value == 1:
                _x1.append(name)
            else:pass
        Optimization_Parameter_Names = _x1
        N_Param = len([x for x in Optimization_Parameter_Names])-2
        Def_Options = {
            "Max_Evaluations": 150000,
            "Number_of_Complexes": (2*N_Param)+1,
            "kstop": 150, #Iterations where the relative improvement of the goal function score (expressed as a %) must be below the Percent_Tolerance in order to terminate the calibration trial due to Convergence
            "Percent_Tolerance": 1e-8,
            "peps": 1e-8,#Mean normalized "geometrical" (complex) value of the goal function that causes termination of the calibration trial
            "Max_Loops": 200000}
        if Options == 0:
            Used_Options = Def_Options
        elif type(Options) == dict:
            Used_Options = Misc.Dictionary_Merge(Def_Options, Options)
        else: raise ValueError("Options dictionary is not formatted correctly, check function description")

        #2)SPOTPY class definition
        class Optimization_Problem_SO:
            #Data definition
            def __init__(self):
                self.Wrapper = Wrapper_Function
                self.GoalFunction = Goal_Function
                self.Input_TS = Input_TS
                self.Evaluation_TS = Evaluation_TS
                self.Variable = Variable
                _x2 = {} #Temp variable that stored the sampling bounds for the active parameters
                for name in Optimization_Parameter_Names[:-2]:
                    _x2[name] = Parameter_Ranges[name]
                self.Parameters = []
                for name, (Distribution, Bounds) in _x2.items():
                    LB, HB = Bounds
                    self.Parameters.append(sp.parameter.Uniform(name, LB, HB))

            #Parameter Sampling
            def parameters(self):
                return sp.parameter.generate(self.Parameters)
            
            #Simulation for each parameter vector
            def simulation(self, vector):
                Param_Dict = dict(zip(Optimization_Parameter_Names, vector))
                Param_Dict["S0"] = Default_Parameters["S0"]
                Param_Dict["Y0"] = Default_Parameters["Y0"]
                Score = self.Wrapper(self.GoalFunction, self.Input_TS, self.Evaluation_TS, Param_Dict, Active_Parameters, Default_Parameters, self.Variable, ET_Ratio, Alternating, Time_Array)
                return [Score]
            
            #Definition of Maximization/Minimization
            def objectivefunction(self, simulation, evaluation):
                    return Max_or_Min * simulation[0]
            
            #Not required due to the wrapper used
            def evaluation(self):
                    return [None]
                
        #3)Data managment options
        Database_path = r"D:\Diplomatikh\Optimization\SCE-UA" #Path used to store the .csv of each individual calibration trial
        Timestamp = str(dt.datetime.now()).replace(":","_")
        File_Name = f"{Subfix}_{Timestamp}"
        Database_Name = os.path.join(Database_path, File_Name)
        print(Database_Name)

        #4)Optimization
        Opt_Problem = Optimization_Problem_SO()
        Opt_Proccess = sp.algorithms.sceua(Opt_Problem, dbname = Database_Name, dbformat = "csv", parallel = "seq", save_sim = True)
        Ini = Opt_Proccess.sample(repetitions = Used_Options["Max_Evaluations"], ngs = Used_Options["Number_of_Complexes"], kstop = Used_Options["kstop"], pcento = Used_Options["Percent_Tolerance"], peps = Used_Options["peps"], max_loop_inc = Used_Options["Max_Loops"])
           
        #5)Results
        Results = sp.analyser.load_csv_results(Database_Name)
        print(Results)
        print(type(Results))
        Goal_Function_Score = float(sp.analyser.get_minlikeindex(Results)[1])
        if Max_or_Min == -1:
             Goal_Function_Score = -Goal_Function_Score
        Optimized_Parameters_Values = [float(x) for x in sp.analyser.get_best_parameterset(Results,1,False)[0]]
        Optimized_Parameters = dict(zip(Optimization_Parameter_Names, Optimized_Parameters_Values))
        print(f"The optimal {Goal_Function.__name__} value for {Variable} was {Goal_Function_Score}")    
        print(f"The optimal parameter vector was:\n{Optimized_Parameters}")
        Database_Name = f"{Database_Name}.csv" 

        return Goal_Function_Score, Optimized_Parameters, Database_Name
    
    if Test_Mode == 1:

         #1)Optimization options check
        Def_Options = {
        "Max_Evaluations": 150000,
        "Number_of_Complexes": 8,
        "kstop": 150, #Iterations where the relative improvement of the goal function score (expressed as a %) must be below the Percent_Tolerance in order to terminate the calibration trial due to Convergence
        "peps": 1e-8,#Mean normalized "geometrical" (complex) value of the goal function that causes termination of the calibration trial
        "Max_Loops": 200000}
        if Options == 0:
            Used_Options = Def_Options
        elif type(Options) == dict:
            Used_Options = Misc.Dictionary_Merge(Def_Options, Options)
        else: raise ValueError("Options dictionary is not formatted correctly, check function description")

        #2)SPOTPY class definition
        class Optimization_SO_TestSuite: #Contains Rosenbrock, Ackley, Sphere, Booth, Easom Functions
             
             #Data definition
            def __init__(self,Model,Parameters):
                self.Model = Model
                self.GoalFunction = sp.objectivefunctions.rmse
                self.Parameters = []
                self.ParameterNames = [x for x in list(Parameters.keys())]
                for name, (Distribution, Bounds) in Parameters.items():
                    LB, HB = Bounds
                    self.Parameters.append(sp.parameter.Uniform(name, LB, HB))

            #Parameter sampling
            def parameters(self):
                return sp.parameter.generate(self.Parameters)
            
            #Simulation for parameter vector
            def simulation(self, vector):
                Param_Array = np.array(vector)
                Score = self.Model(Param_Array)
                return [Score]
            
            #Not required due to the wrapper used
            def evaluation(self):
                    if self.Model.__name__ == "Rosenbrock" or self.Model.__name__ == "Ackley" or self.Model.__name__ == "Sphere":
                         observations = [0]
                    elif self.Model.__name__ == "Easom":
                         observations = [-1]
                    return observations

            #Definition of Maximization/Minimization
            def objectivefunction(self, simulation, evaluation):
                    return self.GoalFunction(evaluation,simulation)
            

            
        #3)TEST_SUITE Problem Definition  (All problems are 2D, Parameters as np.Array)
        def Rosenbrock(Parameters): #f(x*)=0 , x1=x2=1
            '''ΟΡΙΑ ΠΑΡΑΜΕΤΡΩΝ -5<xi<10'''
            Value = ((100*(Parameters[1]-Parameters[0]**2)**2)+(1-Parameters[0])**2)
            return Value
        def Ackley(Parameters): #f(x*)=0 , x1=x2=0
             '''ΟΡΙΑ ΠΑΡΑΜΕΤΡΩΝ -32.768<xi<32.768'''
             Value = -20*np.exp(-0.2*np.sqrt(0.5*np.sum([x**2 for x in Parameters])))-np.exp(0.5*np.sum(np.cos(2*np.pi*Parameters)))+20+np.exp(1)
             return Value
        def Sphere(Parameters): #f(x*)=0 , x1=x2=0
             '''ΟΡΙΑ ΠΑΡΑΜΕΤΡΩΝ -5.12<xi<5.12'''
             Value = np.sum([x**2 for x in Parameters])
             return Value
        def Easom(Parameters): #f(x*)=-1 , x1=x2=π
             '''ΟΡΙΑ ΠΑΡΑΜΕΤΡΩΝ -100<xi<100'''
             Value = -np.cos(Parameters[0])*np.cos(Parameters[1])*np.exp(-((Parameters[0]-np.pi)**2)-((Parameters[1]-np.pi)**2))
             return Value

        #4)Feasible parameter space definition
        Rosenbrock_Space = {
             'x1': ("uniform", (-5, 10)),
             'x2': ("uniform", (-5, 10))}
        Ackley_Space = {
             'x1': ("uniform", (-32.768, 32.768)),
             'x2': ("uniform", (-32.768, 32.768))}
        Sphere_Space = {
             'x1': ("uniform", (-5.12, 5.12)),
             'x2': ("uniform", (-5.12, 5.12))}
        Easom_Space = {
             'x1': ("uniform", (-100, 100)),
             'x2': ("uniform", (-100, 100))}
        
        
        #5)Data Managment Options-Optimization
        Problems = [Rosenbrock, Ackley, Sphere, Easom]
        Eff_Spaces = [Rosenbrock_Space, Ackley_Space, Sphere_Space, Easom_Space]

        for i,j in zip(Problems,Eff_Spaces):
            Database_path = r"D:\Diplomatikh\Optimization\SCE-UA\Test_Suite" #Path used to store the .csv of each individual calibration trial for the Test problem suite
            Timestamp = str(dt.datetime.now()).replace(":","_")
            File_Name = f"{i.__name__}_{Timestamp}"
            Database_Name = os.path.join(Database_path, File_Name)

            #4)Optimization
            Opt_Problem = Optimization_SO_TestSuite(i,j)
            Opt_Proccess = sp.algorithms.sceua(Opt_Problem, dbname = Database_Name, dbformat = "csv", parallel = "seq", save_sim = True)
            Ini = Opt_Proccess.sample(repetitions = Used_Options["Max_Evaluations"], ngs = Used_Options["Number_of_Complexes"], kstop = Used_Options["kstop"], pcento = Used_Options["Percent_Tolerance"], peps = Used_Options["peps"], max_loop_inc = Used_Options["Max_Loops"])

            #5)Results
            Results = sp.analyser.load_csv_results(Database_Name)
            Goal_Function_Score = float(sp.analyser.get_minlikeindex(Results)[1])
            Optimized_Parameters = [float(x) for x in sp.analyser.get_best_parameterset(Results,1,False)[0]]
            print(f"The optimal RMSE value was {i.__name__} for {Goal_Function_Score}")    
            print(f"The optimal parameter vector was:\n{Optimized_Parameters}") 

def e_NSGAII(Wrapper_Function, Goal_Functions, Input_TS, Evaluation_TS, Parameter_Ranges, Active_Parameters, Default_Parameters, Variables, Subfix, Max_or_Mins, ET_Ratios, Alternating = 0, Time_Array = 0, Options = 0, Test_Mode = 0):
     '''Function containing the Multi-Objective optimization algorithm ε-dominated Non Sorted Genetic Algorithm II
      INPUTS: 1) Wrapper_Function = The Multi-Objective Wrapper Function to be used in the calibration trial
              2) Goal_Functions = List of Goal Functions to be used in the calibration trial. Their order on the list matters!
              3) Input_TS = NumPy Array of the form | Precipitaion_TS/PET_TS/Irrigation_TS(Optional)
              4) Evaluation_TS = NumPy Array of the form | | Qobs_TS/SM_TS/ETA_TS
              5) Parameter_Ranges = A dictionary with the initial parameter ranges as values and the names as keys | {"ε", "Uniform", (LB,UB)}
              6) Active_Parameters = A dictionary with the number of parameterts of the submodels as the key and 0 and 1 as values | {"4P",{ε:0, κ:1} | 0=Inactive, 1=Active
              7) Default_Parameters = A dictionary containing all default parameter values(including initial conditions S0, Y0) | {"ε": 0.5, "κ": 0.2}
              8) Variables = List of strings that defines which variables are used for the optimization trial and/or analysis. Need to be in the same order as the goal functions! |"Q"= Runoff, "SM" = Soil Moisture, "ET"= Actual Evapotranspiration
              9) Subfix = String to be used at the end of each .csv containing optimization run results
             10) Max_or_Mins = List of scalars that control if the optimization problems are of maximization or minimization. Need to be in the same order as the goal function! | -1 = Maximization , 1 = Minimization
             12) Alternating (OPTIONAL)= Variable that defines the way that data is splitted in Calibration and Validation periods for the Split Sample Test | 0 = Calibration with the entire TS, 1 = Calibration using only months from odd years, 2 = Calibration using only months from even years , 3 = Calibration using only wet months (September-May) from odd years, 4 = Calibration using only wet months (September-May) from even years
             13) Time_Array (OPTIONAL) = NumPy Array contating the dates of the TS
             14) Options (OPTIONAL) = Dictionary containing the parameter options of the ε-NSGAII of the form: {"ε_values": x0, "Population_Size" : x1,"Iniaital_Pop_Generator": x2, "Selector": x3, "Variator": x4, "Max_Evaluations": x5, "Max_Connected_Runs": x6, "Delta_Improvement": x7,  "Stagnant_Run_Tolerance": x8}
             15) Test_Mode(OPTIONAL) = Scalar, that if set to 1 then all other inputs are ignored and the default testing problem suite runs. Else, the algorithm is configured for an actual calibration trial
      OUTPUTS:1) Optimal_Parameters = NumPy Array of dictionaries with the same keys as Active_Parameters containing the optimal parameter values for each Pareto Optimal candidate solution (through the use of the ε-dominance archive)
              2) Goal_Function_Score = NumPy Array with lists containing the goal function scores of each Pareto Optimal candidate solution as scalars (through the use of the ε-dominance archive)
              3) Final_Archive csv = .csv containing the goal function scores and parameters sets of each Pareto Optimal candidate solution (through the use of the ε-dominance archive) at the end of the optimizaiton process
              4) Progress_Archive_csv = .csv containing the goal function scores and parameters sets of each Pareto Optimal candidate solution (through the use of the ε-dominance archive) through the entire optimizaiton process
              5) Progress_Population_csv = containing the goal function scores and parameters sets of each Pareto Optimal candidate solution through the entire optimizaiton process
              5) Final_Archive_Path = String with the exact path used to store Final_Archive_csv
              6) Progress_Archive_Path = String with the exact path used to store Progress_Archive_csv
              7) Progress_Population_Path = String with the exact path used to store Progress_Population_csv'''
     
    #===LIBRARIES===
    #---Main---
     import os as os
     import numpy as np 
     import platypus as pl
     from platypus import EpsNSGAII, Real
     import datetime as dt
     import matplotlib.pyplot as plt
     import random
     import pandas as pd
     #---My Libraries---
     import Misc_Functions as Misc
     import Zygos as Zyg
     import Goal_Functions as GF

     #Main Script
     if Test_Mode == 0:

        #1)Calculations used to initialize the class
        Number_of_Objectives = len(Goal_Functions)
        _x1 = []
        for name, value in Active_Parameters.items():
            if value == 1:
                _x1.append(name)
            else:pass
        Optimization_Parameter_Names = _x1[:-2]
        Number_of_Parameters = len(Optimization_Parameter_Names)

        #2)Optimization Options Check
        #Default ε-values
        Def_Epsil_Q = {"NSE": 0.001,"NSEsqrt": 0.001,"KGE": 0.001, "RMSE": 1,"ubRMSE":1,"NRMSE":1,"Correlation_Coefficient":0.001}
        Def_Epsil_SM = {"NSE": 0.001,"NSEsqrt": 0.001,"KGE": 0.001, "RMSE": 1,"ubRMSE":1,"NRMSE":1,"Correlation_Coefficient":0.001}
        Def_Epsil_ET = {"NSE": 0.001,"NSEsqrt": 0.01,"KGE": 0.001, "RMSE": 1,"ubRMSE":1,"NRMSE":1,"Correlation_Coefficient":0.001}
        Def_Epsil_ET_Ratio = {"NSE": 0.001,"NSEsqrt": 0.001,"KGE": 0.001, "RMSE": 1,"ubRMSE":1,"NRMSE":1,"Correlation_Coefficient":0.001}
        Def_Epsil_List = [Def_Epsil_Q, Def_Epsil_SM, Def_Epsil_ET, Def_Epsil_ET_Ratio]

        def Make_Def_Options(Goal_Functions, Variables, Def_Epsil, ET_Ratios):
             '''Help Function that creates the Def_Options dictionary based on the combination of goal functions and variables'''
             _epsilons = []
             for i,(gf,var) in enumerate(zip(Goal_Functions, Variables)):
                  if var == "Q":
                       _epsilons.append(Def_Epsil[0][gf.__name__])
                  elif var == "SM":
                       _epsilons.append(Def_Epsil[1][gf.__name__])
                  elif var == "ET" and ET_Ratios[i] == 1:
                       _epsilons.append(Def_Epsil[3][gf.__name__])
                  elif var == "ET":
                       _epsilons.append(Def_Epsil[2][gf.__name__])
                  else:
                       print("Variable can only be: Q, SM or ET & ET_Ratio 0 or 1")

             Def_Options = {"ε_values": _epsilons, #List of floats containing the ε-values for each goal function/variable
            "Population_Size" : 50,
            "Iniaital_Pop_Generator": pl.RandomGenerator(),
            "Selector": pl.TournamentSelector(2),
            "Variator": pl.CompoundOperator(pl.SBX(0.9, 20), pl.PM(1/Number_of_Parameters, 20)),
            "Max_Evaluations": 500000,
            "Max_Connected_Runs": 2000, 
            "Delta_Improvement": 0.01, #Percent improvement of the number of/goal function scores of the candidate solutions in the ε-archive to be used as a tolerance criteion for termination
            "Stagnant_Run_Tolerance": 20} #Number of consecutive runs where if the relative improvement is less that Delta_Improvement then the optimization trial is terminated
             return Def_Options
        #Creation of Def_Options
        Def_Options = Make_Def_Options(Goal_Functions, Variables, Def_Epsil_List, ET_Ratios)
        #Merge check
        if Options == 0:
            Used_Options = Def_Options
        elif type(Options) == dict:
            Used_Options = Misc.Dictionary_Merge(Def_Options, Options)
        else: raise ValueError("Options dictionary is not properly defined, check the function's description")

        #3)Wrapper definitions for Platypus
        def Wrapper_Squared(Param_Vector):
            Parameters = dict(zip(Optimization_Parameter_Names, Param_Vector))
            Parameters["S0"] = Default_Parameters["S0"]
            Parameters["Y0"] = Default_Parameters["Y0"]
            Scores = Wrapper_Function(Goal_Functions, Input_TS, Evaluation_TS, Parameters, Active_Parameters, Default_Parameters, Variables, ET_Ratios, Alternating, Time_Array)
            return Scores
  
        #4)Definition of Multi-Objective Optimization problem
        class Optimization_Problem_MO(pl.Problem):
            def __init__(self):
                 super().__init__(Number_of_Parameters, Number_of_Objectives, 0, Wrapper_Squared)
                 for i, par in enumerate(Optimization_Parameter_Names):
                    self.types[i] = Real(Parameter_Ranges[par][1][0], Parameter_Ranges[par][1][1]) #Definition of LB, UB dynamically for different parameter combinations
                 for i, opt in enumerate(Max_or_Mins):
                      if opt == -1: #Maximization
                           self.directions[i] = pl.Direction.MAXIMIZE
                      elif opt == 1: #Minimization
                           self.directions[i] = pl.Direction.MINIMIZE
                      else: raise ValueError("The value of Max_or_Min can either be 1 for minimzation or -1 for maxnimization\n")

        #5)Extensions so that ε-NSGAII works as intended by Kollat & Reed (2005)
        class Original_Continuation(pl.AdaptiveTimeContinuationExtension):
             def __init__(self,window_size=100, max_window_size=1000, population_ratio=4.0, min_population_size=50, max_population_size=10000,archive_fraction=0.25):
                super().__init__(window_size=window_size,max_window_size=max_window_size,population_ratio=population_ratio,min_population_size=min_population_size,max_population_size=max_population_size )
                self.archive_fraction = archive_fraction

             def Original_Restart(self, algorithm): #Defines the size of the next generation as: Polpulation_Ratio * Number of ε-archive solutions.25% of the next generation are new solutions are takes from the ε-archive while 75% is randomly generated
                Archive = list(algorithm.archive)
                if len(Archive) == 0:
                     return
                New_Pop_Size = int(self.population_ratio*len(Archive))
                New_Pop_Size = max(New_Pop_Size, self.min_population_size)
                New_Pop_Size = min(New_Pop_Size, self.max_population_size)
                #Archive Solution
                Number_of_Archive_Solutions = int(self.archive_fraction*New_Pop_Size)
                Number_of_Archive_Solutions = min(Number_of_Archive_Solutions, len(Archive))
                population = random.sample(Archive, Number_of_Archive_Solutions)
                #New Random Solution
                Number_of_Random_Solutions = New_Pop_Size - len(population)
                Random_Solutions = [algorithm.generator.generate(algorithm.problem) for _ in range(Number_of_Random_Solutions)]
                algorithm.evaluate_all(Random_Solutions)
                population.extend(Random_Solutions)
                #Archive updating
                algorithm.archive.extend(Random_Solutions)
                algorithm.population = population
                algorithm.population_size = len(population)
                self.last_restart = self.iteration
       
        
        #6)Optimization of the problem
        problem = Optimization_Problem_MO()
        algorithm = EpsNSGAII(problem, epsilons =Used_Options["ε_values"],population_size =Used_Options["Population_Size"],generator =Used_Options["Iniaital_Pop_Generator"],selector =Used_Options["Selector"], variator =Used_Options["Variator"])
        algorithm.remove_extension(pl.AdaptiveTimeContinuationExtension)
        Custom_Continuation = Original_Continuation(window_size=100, max_window_size=1000, population_ratio=4.0, min_population_size=50, max_population_size=10000,archive_fraction=0.25)
        algorithm.add_extension(Custom_Continuation)

        #Connected Runs(Terminzation criterion that checks the relative improvement of the ε-archive in different consecutive runs)
        _stagnant_runs = 0 #Counter of consecutive stagnant runs
        _previous_archive_size = 0 #Help variable for initialization
        _max = Used_Options["Max_Evaluations"]
        _conn_max = Used_Options["Max_Connected_Runs"]
        _stag_tol = Used_Options["Stagnant_Run_Tolerance"]
        _delta = Used_Options["Delta_Improvement"]
        #Logging variables
        Archive_Parameters = []
        Archive_Objectives = []
        Population_Parameters = []
        Population_Objectives = []
        Algorithm_Iteration =0
        Connected_Run_Counter = 0

        while algorithm.nfe < _max and _stagnant_runs < _stag_tol:
          Target_Nfe = min(_max, algorithm.nfe + _conn_max)
          Connected_Run_Counter += 1
          while algorithm.nfe < Target_Nfe:
               algorithm.step()

               #Logger
               Algorithm_Iteration += 1
               Archive_State = algorithm.archive
               Population_State = algorithm.population

               #Archive
               for solution in Archive_State:
                    #Initialization | Restart of help variables
                    _arc_par = [] #Help variable storing the list of parameter values and the iteration number for each solution of the Archive_State
                    _arc_obj = [] #Help variable storing the list of goal function scores and the iteration number for each solution of the Archive_State
                    for x in solution.variables:
                         _arc_par.append(x)
                    _arc_par.append(Algorithm_Iteration)
                    Archive_Parameters.append(_arc_par)
                    for y in solution.objectives:
                         _arc_obj.append(y)
                    _arc_obj.append(Algorithm_Iteration)
                    Archive_Objectives.append(_arc_obj)

               #Population
               for solution in Population_State:
                    #Initialization | Restart of help variables
                    _pop_par = [] #Help variable storing the list of parameter values and the iteration number for each solution of the Population_State
                    _pop_obj = [] #Help variable storing the list of goal function scores and the iteration number for each solution of the Population_State
                    for x in solution.variables:
                         _pop_par.append(x)
                    _pop_par.append(Algorithm_Iteration)
                    Population_Parameters.append( _pop_par)
                    for y in solution.objectives:
                         _pop_obj.append(y)
                    _pop_obj.append(Algorithm_Iteration)
                    Population_Objectives.append(_pop_obj)

          #Improvement check
          Archive_Size = len(algorithm.archive)
          Improvement = getattr(algorithm.archive, "improvements", 0)

          if _previous_archive_size > 0:
               Archive_Growth = (Archive_Size - _previous_archive_size)/_previous_archive_size
               Archive_Improvement = (Improvement - _previous_improvement)/max(_previous_improvement,1)

               if Archive_Growth < _delta and Archive_Improvement <_delta:
                    _stagnant_runs += 1
               else:
                    _stagnant_runs = 0
          
          #Updating of Archive Size and Improvement
          _previous_archive_size = Archive_Size
          _previous_improvement = Improvement
          Custom_Continuation.Original_Restart(algorithm)

        #7)Results
        print("==================")
        print("==================")
        print("END OF CALIBRATION\n")
        print("Diagnostics\n")
        print(f"The ε-archive contained {len(list(algorithm.archive))} solutions")
        print(f"The final population contained {len(list(algorithm.population))} solutions")
        print(f"In the connected run {Connected_Run_Counter}, {algorithm.nfe}/{_max} iterations were excecuted. There were {_stagnant_runs}\{_stag_tol} runs without improvement")
        _opt_par_dict_list = [] #Help variable that stores a list of dictionaries containing the Pareto Optimal parameter sets
        _opt_obj_list = [] #Help variable that stores a list of dictionaries containing the Pareto Optimal goal function scores
        for i, solution in enumerate(algorithm.archive):
             print("==================")
             print(f"Solution {i+1}\n")
             _opt_par_val = [] #Help variable that stores the values of each unique parameter for each Pareto Optimal solution
             _opt_obj = [] #Help variable that stores the values of each goal function score for each Pareto Optimal solution
             for name, value in zip(Optimization_Parameter_Names, solution.variables):
                  print(f"Parameter {name}: {value}")
                  _opt_par_val.append(value)
             _opt_var_dict = dict(zip(Optimization_Parameter_Names, _opt_par_val)) #Help variable that stores as a dictionary the names and values of the parameters for each Pareto Optimal solution
             _opt_par_dict_list.append(_opt_var_dict)  
             print("\n")
             for i, obj in enumerate(Goal_Functions):
                  print(f"Goal function {obj.__name__} : {solution.objectives[i]}")
                  _opt_obj.append(solution.objectives[i])
             _opt_obj_list.append(_opt_obj)
             
        #Output creation
        Optimal_Parameters = np.array(_opt_par_dict_list, dtype=object)
        Goal_Function_Score = np.array(_opt_obj_list)

        #8)Oragnizing data in .csv and return
        print(Optimal_Parameters)
        print(Goal_Function_Score)
        Obj_Func_Headers = [f"{x.__name__}_{i+1}" for i, x in enumerate(Goal_Functions)]

        #ε-dominance archive !!!!!!!!! FA = FINAL ARCHIVE, PA = PROGRESS ARCHIVE, PP = PROGRESS POPULATION
        Archive_Obj_dataframe = pd.DataFrame(Goal_Function_Score, columns = Obj_Func_Headers)
        Archive_Param_dataframe = pd.DataFrame(list(Optimal_Parameters), columns = Optimization_Parameter_Names)
        Archive_Dataframe = pd.merge(Archive_Param_dataframe, Archive_Obj_dataframe, how = "outer",on = None, left_index = True, right_index = True)
        Database_Path = r"D:\Diplomatikh\Optimization\e_NSGAII" #Path used to store ε-NSGA II optimization results
        Timestamp = str(dt.datetime.now()).replace(":","_")
        File_Name_FA = f"FA_{Subfix}_{Timestamp}.csv"
        Final_Archive_Path = os.path.join(Database_Path, File_Name_FA)
        Archive_Dataframe.to_csv(Final_Archive_Path, encoding = "utf-8-sig")

        #Full Archive Progress
        Obj_Func_Headers.append("Iteration")
        Param_Headers = Optimization_Parameter_Names
        Param_Headers.append("Iteration")
        #pd.DataFrame and export
        Archive_Prog_Obj_Dataframe = pd.DataFrame(np.array(Archive_Objectives), columns = Obj_Func_Headers)
        Archive_Prog_Param_Dataframe = pd.DataFrame(np.array(Archive_Parameters), columns = Param_Headers)
        Archive_Progress_Dataframe = pd.merge(Archive_Prog_Param_Dataframe, Archive_Prog_Obj_Dataframe, how = "outer",on = None, left_index = True, right_index = True)
        File_Name_PA = f"PA_{Subfix}_{Timestamp}.csv"
        Progress_Archive_Path = os.path.join(Database_Path, File_Name_PA)
        Archive_Progress_Dataframe.to_csv(Progress_Archive_Path, encoding = "utf-8-sig")

        #Full Population Progress
        Population_Prog_Obj_Dataframe = pd.DataFrame(np.array(Population_Objectives) ,columns = Obj_Func_Headers)
        Population_Prog_Param_Dataframe = pd.DataFrame(np.array(Population_Parameters), columns = Param_Headers)
        Population_Progress_Dataframe = pd.merge(Population_Prog_Param_Dataframe, Population_Prog_Obj_Dataframe,how = "outer",on = None, left_index = True, right_index = True)
        File_Name_PP = f"PP_{Subfix}_{Timestamp}.csv"
        Progress_Population_Path = os.path.join(Database_Path, File_Name_PP)
        Population_Progress_Dataframe.to_csv(Progress_Population_Path, encoding = "utf-8-sig")

        return Optimal_Parameters, Goal_Function_Score, Final_Archive_Path, Progress_Archive_Path, Progress_Population_Path
     
     if Test_Mode:
          '''!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
          #Problems:
          # 1)ZDT4-Local Minima check | 10 Variables & 2 Objectives | Optim: 0 <= x1 <= 1, xi = 0 \ f1 = x1, f2 = 1 - sqrt(f1)
            2)DTLZ7-Population cluster check for different regions | 19 Variables & 2 Objectives | Optim: xi = 0 \ f1 = x1, f2 = 4 - f1(1+sin(3πf1))
            3)DTLZ4-Value retention check| 9 Variables, 2 Objectives & alpha = 100 | Optim: xi = 0.5 \ sum(fi^2) = 1
            4)WFG1-Complex problem benchmarking| 11 Variable & 10 Objectives | Smooth Pareto Front'''
          

        #1)Extensions so that ε-NSGAII works as intended by Kollat & Reed (2005)
          class Original_Continuation(pl.AdaptiveTimeContinuationExtension):
             def __init__(self,window_size=100, max_window_size=1000, population_ratio=4.0, min_population_size=50, max_population_size=10000,archive_fraction=0.25):
                super().__init__(window_size=window_size,max_window_size=max_window_size,population_ratio=population_ratio,min_population_size=min_population_size,max_population_size=max_population_size )
                self.archive_fraction = archive_fraction

             def Original_Restart(self, algorithm): #Defines the size of the next generation as: Polpulation_Ratio * Number of ε-archive solutions.25% of the next generation are new solutions are takes from the ε-archive while 75% is randomly generated
                Archive = list(algorithm.archive)
                if len(Archive) == 0:
                     return
                New_Pop_Size = int(self.population_ratio*len(Archive))
                New_Pop_Size = max(New_Pop_Size, self.min_population_size)
                New_Pop_Size = min(New_Pop_Size, self.max_population_size)
                #Archive Solution
                Number_of_Archive_Solutions = int(self.archive_fraction*New_Pop_Size)
                Number_of_Archive_Solutions = min(Number_of_Archive_Solutions, len(Archive))
                population = random.sample(Archive, Number_of_Archive_Solutions)
                #New Random Solution
                Number_of_Random_Solutions = New_Pop_Size - len(population)
                Random_Solutions = [algorithm.generator.generate(algorithm.problem) for _ in range(Number_of_Random_Solutions)]
                algorithm.evaluate_all(Random_Solutions)
                population.extend(Random_Solutions)
                #Archive updating
                algorithm.archive.extend(Random_Solutions)
                algorithm.population = population
                algorithm.population_size = len(population)
                self.last_restart = self.iteration

        #2)Creation of "true" Pareto Fronts
          def Pareto_Fronts(problem): #Function that returns the "true" Pareto Front corresponding to the problem that is stored in the problem variable. The front for DTLZ7 and WFG1 were created from the use of the algorithm for 50 stagnant runs and 50.000.000 Maximum Evaluations
               problem_name = type(problem).__name__
               if problem_name == "ZDT4":
                    f1 = np.linspace(0,1,1000)
                    f2 = 1- np.sqrt(f1)
                    Pareto_Front = [f1, f2]
                    return Pareto_Front
               elif problem_name == "DTLZ7":
                    Obj = pd.read_csv(r"D:\Diplomatikh\Optimization\e_NSGAII\Test_Suite\Pareto_Fronts_DTLZ7.csv")  #Path used to store the "true" DTLZ7 Pareto front
                    f1_1 = Obj["obj1_1"]
                    f2_1 = Obj["obj2_1"]
                    f1_2 = Obj["obj1_2"]
                    f2_2 = Obj["obj2_2"]
                    Pareto_Front = [f1_1, f2_1, f1_2, f2_2]
                    return Pareto_Front
               elif problem_name == "DTLZ4":
                    theta = np.linspace(0, np.pi/2, 1000)
                    f1 = np.cos(theta)
                    f2 = np.sin(theta)
                    Pareto_Front = [f1, f2]
                    return Pareto_Front
               elif problem_name == "WFG1":
                    Obj = pd.read_csv(r"D:\Diplomatikh\Optimization\e_NSGAII\Test_Suite\Pareto_Fronts_WFG1.csv") #Path used to store the "true" WFG1 Pareto front
                    f1 = Obj["obj1"]
                    f2 = Obj["obj2"]
                    Pareto_Front = [f1, f2]
                    return Pareto_Front
 
               else: raise ValueError("The problem defined does not exist")
 
        
        #3)Optimization of the problem
          Problems = [pl.problems.ZDT4(), pl.problems.DTLZ7(), pl.problems.DTLZ4(), pl.problems.WFG1()]
          for i, problem in enumerate(Problems):

               #Main Data
               Number_of_Parameters = problem.nvars
               #Creation of Def_Options
               Def_Options = {"ε_values": [0.01]*problem.nobjs, #List of floats containing the ε-values for each goal function/variable
               "Population_Size" : 50,
               "Iniaital_Pop_Generator": pl.RandomGenerator(),
               "Selector": pl.TournamentSelector(2),
               "Variator": pl.CompoundOperator(pl.SBX(0.9, 20), pl.PM(1/Number_of_Parameters, 20)),
               "Max_Evaluations": 500000,
               "Max_Connected_Runs": 2000, 
               "Delta_Improvement": 0.01, #Percent improvement of the number of/goal function scores of the candidate solutions in the ε-archive to be used as a tolerance criteion for termination
               "Stagnant_Run_Tolerance": 20} #Number of consecutive runs where if the relative improvement is less that Delta_Improvement then the optimization trial is terminated

               #Merge check
               if Options == 0:
                    Used_Options = Def_Options
               elif type(Options) == dict:
                    Used_Options = Misc.Dictionary_Merge(Def_Options, Options)
               else: raise ValueError("Options dictionary is not properly defined, check the function's description")
               algorithm = EpsNSGAII(problem, epsilons =Used_Options["ε_values"],population_size =Used_Options["Population_Size"],generator =Used_Options["Iniaital_Pop_Generator"],selector =Used_Options["Selector"], variator =Used_Options["Variator"])
               algorithm.remove_extension(pl.AdaptiveTimeContinuationExtension)
               Custom_Continuation = Original_Continuation(window_size=100, max_window_size=1000, population_ratio=4.0, min_population_size=50, max_population_size=10000,archive_fraction=0.25)
               algorithm.add_extension(Custom_Continuation)

          #Connected Runs(Terminzation criterion that checks the relative improvement of the ε-archive in different consecutive runs)
               _stagnant_runs = 0 #Counter of consecutive stagnant runs
               _previous_archive_size = 0 #Help variable for initialization
               _previous_improvement = 0
               _max = Used_Options["Max_Evaluations"]
               _conn_max = Used_Options["Max_Connected_Runs"]
               _stag_tol = Used_Options["Stagnant_Run_Tolerance"]
               _delta = Used_Options["Delta_Improvement"]
          #Logging variables
               Archive_Parameters = []
               Archive_Objectives = []
               Population_Parameters = []
               Population_Objectives = []
               Algorithm_Iteration =0
               Connected_Run_Counter = 0

               while algorithm.nfe < _max and _stagnant_runs < _stag_tol:
                    Target_Nfe = min(_max, algorithm.nfe + _conn_max)
                    Connected_Run_Counter += 1
                    while algorithm.nfe < Target_Nfe:
                         algorithm.step()

                         #Logger
                         Algorithm_Iteration += 1
                         Archive_State = algorithm.archive
                         Population_State = algorithm.population

                         #Archive
                         for solution in Archive_State:
                              #Initialization | Restart of help variables
                              _arc_par = [] #Help variable storing the list of parameter values and the iteration number for each solution of the Archive_State
                              _arc_obj = [] #Help variable storing the list of goal function scores and the iteration number for each solution of the Archive_State
                              for x in solution.variables:
                                   _arc_par.append(x)
                              _arc_par.append(Algorithm_Iteration)
                              Archive_Parameters.append(_arc_par)
                              for y in solution.objectives:
                                   _arc_obj.append(y)
                              _arc_obj.append(Algorithm_Iteration)
                              Archive_Objectives.append(_arc_obj)

                         #Population
                         for solution in Population_State:
                              #Initialization | Restart of help variables
                              _pop_par = [] #Help variable storing the list of parameter values and the iteration number for each solution of the Population_State
                              _pop_obj = [] #Help variable storing the list of goal function scores and the iteration number for each solution of the Population_State
                              for x in solution.variables:
                                   _pop_par.append(x)
                              _pop_par.append(Algorithm_Iteration)
                              Population_Parameters.append( _pop_par)
                              for y in solution.objectives:
                                   _pop_obj.append(y)
                              _pop_obj.append(Algorithm_Iteration)
                              Population_Objectives.append(_pop_obj)

                    #Improvement check
                    Archive_Size = len(algorithm.archive)
                    Improvement = getattr(algorithm.archive, "improvements", 0)

                    if _previous_archive_size > 0:
                         Archive_Growth = (Archive_Size - _previous_archive_size)/_previous_archive_size
                         Archive_Improvement = (Improvement - _previous_improvement)/max(_previous_improvement,1)

                         if Archive_Growth < _delta and Archive_Improvement <_delta:
                              _stagnant_runs += 1
                         else:
                              _stagnant_runs = 0
               
                    #Ανανέωση Archive Size και Improvement
                    _previous_archive_size = Archive_Size
                    _previous_improvement = Improvement
                    Custom_Continuation.Original_Restart(algorithm)

               #3)Results
               Archive = algorithm.archive
               Objectives = []
               for solution in Archive:
                    temp = []
                    for obj in solution.objectives:
                         temp.append(obj)
                    Objectives.append(temp)
               Path = r"D:\Diplomatikh\Optimization\e_NSGAII\Test_Suite" #Path used to store the results of the Test Suite
               Name = f"New_{type(problem).__name__}.csv"
               Full_Name = os.path.join(Path, Name)
               Objectives_df = pd.DataFrame(np.array(Objectives), columns = ["obj1", "obj2"])
               Objectives_df.to_csv(Full_Name, encoding = "utf-8-sig")

               print("==================")
               print("==================")
               print("END OF CALIBRATION\n")
               print(f"PROBLEM: {type(problem).__name__}")
               print("Diagnostics\n")
               print(f"The ε-archive contained {len(list(algorithm.archive))} solutions")
               print(f"The final population contained {len(list(algorithm.population))} solutions")
               print(f"In the connected run {Connected_Run_Counter} , {algorithm.nfe}/{_max} iterations were excecuted. There were {_stagnant_runs}\{_stag_tol} runs without improvement")
               for solution in algorithm.archive:
                    for i, value in enumerate(solution.variables):
                         print(f"Parameter {i}: {value}")
                    for j, score in enumerate(solution.objectives):
                         print(f"Goal Function F{j}: {score}")
               print("Diagnostics\n")
               print(f"The ε-archive contained {len(list(algorithm.archive))} solutions")
               print(f"The final population contained {len(list(algorithm.population))} solutions")
               print(f"In the connected run {Connected_Run_Counter} , {algorithm.nfe}/{_max} iterations were excecuted. There were {_stagnant_runs}\{_stag_tol} runs without improvement")
               
               #4)Plot printing
               F1 = [solutions.objectives[0] for solutions in algorithm.result]
               F2 = [solutions.objectives[1] for solutions in algorithm.result]

               fig, ax = plt.subplots(figsize = (8, 6))
               #Scatter Plot
               ax.scatter(F1, F2,  s = 10, color = "black", alpha = 0.8, label = "Best Approximated Pareto Front")
               #Line Plot
               Pareto_Objectives = Pareto_Fronts(problem)
               if type(problem).__name__ != "DTLZ7":
                    ax.plot(Pareto_Objectives[0], Pareto_Objectives[1], color = "red", linewidth = 2, label = "True Pareto Front")
                    ax.set_xlabel("F1")
                    ax.set_ylabel("F2")
                    ax.legend()
                    ax.grid(True)
                    fig.suptitle(f"{type(problem).__name__}")
                    fig.tight_layout
                    plt.show()
               else:
                    ax.plot(Pareto_Objectives[0], Pareto_Objectives[1], color = "red", linewidth = 2, label = "True Pareto Front")
                    ax.plot(Pareto_Objectives[2], Pareto_Objectives[3], color = "red", linewidth = 2)
                    ax.set_xlabel("F1")
                    ax.set_ylabel("F2")
                    ax.legend()
                    ax.grid(True)
                    fig.suptitle(f"{type(problem).__name__}")
                    fig.tight_layout
                    plt.show()

     return None


        
        



