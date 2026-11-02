'''Αυτό το .py περιέχει τους αλγόριθμους βελτιστοποίησης SCE-UA(Single-Objective) και ε-NSGAII(Multi-Objective) σε μορφή Function'''

def SCE_UA(Wrapper_Function, Goal_Function, Input_TS, Evaluation_TS, Parameter_Ranges, Active_Parameters, Default_Parameters, Variable, Subfix, Max_or_Min = -1, Options=0, ET_Ratio=0, Alternating=0, Time_Array=0, Test_Mode=0):
    '''Ο Single-Objective αλγόριθμος βελτιστοποίησης Shuffled Complex Evolution-University of Arizona σε μορφή Function μέσω SPOTPY
       INPUTS: 1) Wrapper_Function = Το wrapper function που θα χρησιμοποιηθεί για την βελτιστοποίηση (δες Zygos.py)
               2) Goal_Function = Το Goal Function που θα χρησιμοποιήσει το wrapper (δες Goal_Functions.py)
               3) Input_TS = Numpy Array της μορφής(rows) | Precipitaion_TS/PET_TS/Irrigation_TS(Optional)
               4) Evaluation_TS = Numpy Array της μορφής(rows) | Qobs_TS/SM_TS/ETA_TS
               5) Parameter_Ranges = Λεξικό της μορφής: {Όνομα Παραμέτρου: (Κατανομή, (Κάτω Όριο, Πάνω Όριο))}
               6) Active_Parameters = Λεξικό που δείχνει ποιές παράμετροι είναι ενεργές της μορφής | ε:0, κ:1 | 0=Ανενεργή, 1=Ενεργή
               7) Default_Parameters = Λεξικό που εμπεριέχει τις default τιμές των παραμέτρων του μοντέλου (Και για τις 9 & Αρχικές συνθήκες)
               8) Variable = String που καθορίζει ποιά είναι η μεταβλητή βάσει της οποίας θα γίνει η βαθμονόμηση |"Q"=Απορροή, "SM" = Εδαφική Υγρασία, "ET"=Πραγματική Εξατμισοδιαπνοή
               9) Subfix = Κάποιο string που να χαρακτηρίζει το optimization run
               10) Max_or_Min = Scalar που ελέγχει εαν ο αλγόριθμος είναι ρυθμισμένος για μεγιστοποίηση ή ελαχιστοποίηση | -1 = Μεγιστοποίηση , 1 = Ελαχιστοποίηση
               11) Options (OPTIONAL) = Λεξικό που περιέχει τις ρυθμίσεις των παραμέτρων του SCE-UA με την εξής μορφή: {Optimization: x0, N_Complexes : x1, Generation_Convergence: x2, Relative_Improvement: x3, Absolute_Convergence: x4, Maximum_Evaluations: x5}
               12) ET_Ratio (OPTIONAL) = Εάν οριστεί ως 1 τότε υπολογίζεται ο λόγος ETA/PET για observed και simulated δεδομένα μέσω ET_Ratio από Misc_Functions.py. Για τιμή 1 default βαθμονόμηση για ET_Ratio |1=Ενεργό, 0=Ανενεργό
               13) Alternating (OPTIONAL)= Μεταβλητή που καθορίζει τον τρόπο που διαχωρίζονται τα δεδομένα για Βαθμονόμηση/Επαλήθευση | 0 = Βαθμονόμηση σε ολόκληρη την χρονοσειρά, 1 = Βαθμονόμηση για μονά έτη, 2 = Βαθμονόμηση για ζυγά έτη, 3 = Βαθμονόμηση για μονά έτη & μόνο υγρούς μήνες, 4 = Βαθμονόμηση για ζυγά έτη & μόνο υγρούς μήνες
               14) Time_Array (OPTIONAL) = NumPy Array που εμπεριέχει τις ημερομηνίες της χρονοσειράς
               15) Test_Mode(OPTIONAL) = Εάν οριστεί ως 1 τότε αγνοούνται τα άλλα δεδομένα και τρέχει το default testing suite προβλημάτων, εαν οριστεί ίσο με 0 τότε μπορεί να βαθμονομήσει κανονικά το υδρολογικό μοντέλο
        OUTPUTS:1) Goal_Function_Score = Scalar τιμή της στοχικής που επιλέχθηκε
                2) Optimal_Parameters = Λεξικό με τα ίδια keys με Active_Parameters που εμπεριέχει τις βελτιστοποιημένες παραμέτρους
                3) Progress csv = Αρχείο .csv που δείχνει την πρόοδο του optimization run
                4) Database_Name = String με το ακριβές path του Progress csv'''
    #===ΒΙΒΛΙΟΘΗΚΕΣ===
    #---Βασικές Βιβλιοθήκες---
    import os as os
    import numpy as np 
    import spotpy as sp
    import datetime as dt
    #---Δικές μου βιβλιοθήκες---
    import Misc_Functions as Misc
    import Zygos as Zyg
    import Goal_Functions as GF


    if Test_Mode == 0:
        #1)Έλεγχος ρυθμίσεων βελτιστοποίησης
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
            "kstop": 150, #Επαναλήψεις όπου η σχετική βελτίωση της στοχικής (σε %) πρέπει να είναι κάτω απο το Percent_Tolerance ώστε να τερματιστεί η βελτιστοποίηση λόγω Convergence
            "Percent_Tolerance": 1e-8,
            "peps": 1e-8,#Μέση κανονικοποιημένη γεωμετρική τιμή της στοχικής κάτω της οποίας τερματίζεται η βελτιστοποίηση
            "Max_Loops": 200000}
        if Options == 0:
            Used_Options = Def_Options
        elif type(Options) == dict:
            Used_Options = Misc.Dictionary_Merge(Def_Options, Options)
        else: raise ValueError("Το λεξικό options δεν είχε κατάλληλη μορφή, δες περιγραφή function")

        #2)Ορισμός κλάσης SPOTPY
        class Optimization_Problem_SO:
            #Ορισμός δεδομένων
            def __init__(self):
                self.Wrapper = Wrapper_Function
                self.GoalFunction = Goal_Function
                self.Input_TS = Input_TS
                self.Evaluation_TS = Evaluation_TS
                self.Variable = Variable
                _x2 = {} #Κρατά τα όρια δειγματοληψίας παραμέτρων μόνο για τις ενεργές παραμέτρους
                for name in Optimization_Parameter_Names[:-2]:
                    _x2[name] = Parameter_Ranges[name]
                self.Parameters = []
                for name, (Distribution, Bounds) in _x2.items():
                    LB, HB = Bounds
                    self.Parameters.append(sp.parameter.Uniform(name, LB, HB))

            #Δειγαμτοληψία παραμέτρων
            def parameters(self):
                return sp.parameter.generate(self.Parameters)
            
            #Προσομοίωση για το διάνυσμα παραμέτρων
            def simulation(self, vector):
                Param_Dict = dict(zip(Optimization_Parameter_Names, vector))
                Param_Dict["S0"] = Default_Parameters["S0"]
                Param_Dict["Y0"] = Default_Parameters["Y0"]
                Score = self.Wrapper(self.GoalFunction, self.Input_TS, self.Evaluation_TS, Param_Dict, Active_Parameters, Default_Parameters, self.Variable, ET_Ratio, Alternating, Time_Array)
                return [Score]
            
            #Ορισμός Ελαχιστοποίησης/Μεγιστοποίησης
            def objectivefunction(self, simulation, evaluation):
                    return Max_or_Min * simulation[0]
            
            #Λόγω wrapper δεν απαιτείται
            def evaluation(self):
                    return [None]
                
        #3)Ρυθμίσεις διαχείρισης δεδομένων
        Database_path = r"D:\Diplomatikh\Optimization\SCE-UA"
        Timestamp = str(dt.datetime.now()).replace(":","_")
        File_Name = f"{Subfix}_{Timestamp}"
        Database_Name = os.path.join(Database_path, File_Name)
        print(Database_Name)

        #4)Βελτιστοποίηση
        Opt_Problem = Optimization_Problem_SO()
        Opt_Proccess = sp.algorithms.sceua(Opt_Problem, dbname = Database_Name, dbformat = "csv", parallel = "seq", save_sim = True)
        Ini = Opt_Proccess.sample(repetitions = Used_Options["Max_Evaluations"], ngs = Used_Options["Number_of_Complexes"], kstop = Used_Options["kstop"], pcento = Used_Options["Percent_Tolerance"], peps = Used_Options["peps"], max_loop_inc = Used_Options["Max_Loops"])
           
        #5)Αποτελέσματα
        Results = sp.analyser.load_csv_results(Database_Name)
        print(Results)
        print(type(Results))
        Goal_Function_Score = float(sp.analyser.get_minlikeindex(Results)[1])
        if Max_or_Min == -1:
             Goal_Function_Score = -Goal_Function_Score
        Optimized_Parameters_Values = [float(x) for x in sp.analyser.get_best_parameterset(Results,1,False)[0]]
        Optimized_Parameters = dict(zip(Optimization_Parameter_Names, Optimized_Parameters_Values))
        print(f"Το βέλτιστο {Goal_Function.__name__} για {Variable} ήταν {Goal_Function_Score}")    
        print(f"Οι βέλτιστες παράμετροι ήταν:\n{Optimized_Parameters}")
        Database_Name = f"{Database_Name}.csv" 

        return Goal_Function_Score, Optimized_Parameters, Database_Name
    
    if Test_Mode == 1:

         #1)Έλεγχος ρυθμίσεων βελτιστοποίησης
        Def_Options = {
        "Max_Evaluations": 150000,
        "Number_of_Complexes": 8,
        "kstop": 150, #Επαναλήψεις όπου η σχετική βελτίωση της στοχικής (σε %) πρέπει να είναι κάτω απο το Percent_Tolerance ώστε να τερματιστεί η βελτιστοποίηση λόγω Convergence
        "Percent_Tolerance": 1e-8,
        "peps": 1e-8,#Μέση κανονικοποιημένη γεωμετρική τιμή της στοχικής κάτω της οποίας τερματίζεται η βελτιστοποίηση
        "Max_Loops": 200000}
        if Options == 0:
            Used_Options = Def_Options
        elif type(Options) == dict:
            Used_Options = Misc.Dictionary_Merge(Def_Options, Options)
        else: raise ValueError("Το λεξικό options δεν είχε κατάλληλη μορφή, δες περιγραφή function")

        #2)Ορισμός κλάσης SPOTPY

        class Optimization_SO_TestSuite: #Περιέχει Rosenbrock, Ackley, Sphere, Booth, Easom Functions
             
             #Ορισμός δεδομένων
            def __init__(self,Model,Parameters):
                self.Model = Model
                self.GoalFunction = sp.objectivefunctions.rmse
                self.Parameters = []
                self.ParameterNames = [x for x in list(Parameters.keys())]
                for name, (Distribution, Bounds) in Parameters.items():
                    LB, HB = Bounds
                    self.Parameters.append(sp.parameter.Uniform(name, LB, HB))

            #Δειγαμτοληψία παραμέτρων
            def parameters(self):
                return sp.parameter.generate(self.Parameters)
            
            #Προσομοίωση για το διάνυσμα παραμέτρων
            def simulation(self, vector):
                Param_Array = np.array(vector)
                Score = self.Model(Param_Array)
                return [Score]
            
            #Λόγω wrapper δεν απαιτείται
            def evaluation(self):
                    if self.Model.__name__ == "Rosenbrock" or self.Model.__name__ == "Ackley" or self.Model.__name__ == "Sphere":
                         observations = [0]
                    elif self.Model.__name__ == "Easom":
                         observations = [-1]
                    return observations

            #Ορισμός Ελαχιστοποίησης/Μεγιστοποίησης
            def objectivefunction(self, simulation, evaluation):
                    return self.GoalFunction(evaluation,simulation)
            

            
        #3) Ορισμός Προβλημάτων TEST_SUITE (ΟΛΑ ΤΑ ΠΡΟΒΛΗΜΑΤΑ 2D, Parameters ως np.Array)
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

        #4)Ορισμός Εφικτού χώρου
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
        
        
        #5)Ρυθμίσεις Διαχείρισης Δεδομένων-Βελτιστοποίηση
        Problems = [Rosenbrock, Ackley, Sphere, Easom]
        Eff_Spaces = [Rosenbrock_Space, Ackley_Space, Sphere_Space, Easom_Space]

        for i,j in zip(Problems,Eff_Spaces):
            Database_path = r"D:\Diplomatikh\Optimization\SCE-UA\Test_Suite"
            Timestamp = str(dt.datetime.now()).replace(":","_")
            File_Name = f"{i.__name__}_{Timestamp}"
            Database_Name = os.path.join(Database_path, File_Name)

            #4)Βελτιστοποίηση
            Opt_Problem = Optimization_SO_TestSuite(i,j)
            Opt_Proccess = sp.algorithms.sceua(Opt_Problem, dbname = Database_Name, dbformat = "csv", parallel = "seq", save_sim = True)
            Ini = Opt_Proccess.sample(repetitions = Used_Options["Max_Evaluations"], ngs = Used_Options["Number_of_Complexes"], kstop = Used_Options["kstop"], pcento = Used_Options["Percent_Tolerance"], peps = Used_Options["peps"], max_loop_inc = Used_Options["Max_Loops"])

            #5)Αποτελέσματα
            Results = sp.analyser.load_csv_results(Database_Name)
            Goal_Function_Score = float(sp.analyser.get_minlikeindex(Results)[1])
            Optimized_Parameters = [float(x) for x in sp.analyser.get_best_parameterset(Results,1,False)[0]]
            print(f"Το βέλτιστο RMSE για {i.__name__} ήταν {Goal_Function_Score}")    
            print(f"Οι βέλτιστες παράμετροι ήταν:\n{Optimized_Parameters}") 

def e_NSGAII(Wrapper_Function, Goal_Functions, Input_TS, Evaluation_TS, Parameter_Ranges, Active_Parameters, Default_Parameters, Variables, Subfix, Max_or_Mins, ET_Ratios, Alternating = 0, Time_Array = 0, Options = 0, Test_Mode = 0):
     '''Ο πολυκρητηριακός αλγόριθμος βελτιστοποίησης ε-dominated Non Sorted Genetic Algorithm II μέσω της βιβλιοθήκης platypus
      INPUTS: 1) Wrapper_Function = Το wrapper function που θα χρησιμοποιηθεί για την βελτιστοποίηση (δες Zygos.py)
              2) Goal_Functions = Λίστα που θα περιέχει τις στοχικές συναρτήσεις που θα χρησιμοποιηθούν στην πολυκρητηρική βελτιστοποίηση. ΠΡΟΣΟΧΗ ΣΤΗΝ ΣΕΙΡΑ ΤΟΥΣ!!!
              3) Input_TS = Numpy Array της μορφής(rows) | Precipitaion_TS/PET_TS/Irrigation_TS(Optional)
              4) Evaluation_TS = Numpy Array της μορφής(rows) | Qobs_TS/SM_TS/ETA_TS
              5) Parameter_Ranges = Λεξικό της μορφής: {Όνομα Παραμέτρου: (Κατανομή, (Κάτω Όριο, Πάνω Όριο))}
              6) Active_Parameters = Λεξικό που δείχνει ποιές παράμετροι είναι ενεργές της μορφής | ε:0, κ:1 | 0=Ανενεργή, 1=Ενεργή
              7) Default_Parameters = Λεξικό που εμπεριέχει τις default τιμές των παραμέτρων του μοντέλου (Και για τις 9 & Αρχικές συνθήκες)
              8) Variables = Λίστα με string που καθορίζει ποιά είναι η μεταβλητή βάσει της οποίας θα γίνει η βαθμονόμηση. ΝΑ ΑΝΤΙΣΤΟΙΧΕΙ ΣΤΗΝ ΣΕΙΡΑ ΤΩΝ Goal_Function |"Q"=Απορροή, "SM" = Εδαφική Υγρασία, "ET"=Πραγματική Εξατμισοδιαπνοή
              9) Subfix = Κάποιο string που να χαρακτηρίζει το optimization run
             10) Max_or_Mins = Λίστα με Scalars που ελέγχει εαν ο αλγόριθμος είναι ρυθμισμένος για μεγιστοποίηση ή ελαχιστοποίηση.  ΝΑ ΑΝΤΙΣΤΟΙΧΕΙ ΣΤΗΝ ΣΕΙΡΑ ΤΩΝ Goal_Function | -1 = Μεγιστοποίηση , 1 = Ελαχιστοποίηση
             11) ET_Ratios = Λίστα με integer που καθορίζει εαν υπολογίζεται ο λόγος ETA/PET για observed και simulated δεδομένα μέσω ET_Ratio από Misc_Functions.py. ΝΑ ΑΝΤΙΣΤΟΙΧΕΙ ΣΤΗΝ ΣΕΙΡΑ ΤΩΝ Goal_Function |1=Ενεργό, 0=Ανενεργό
             12) Alternating (OPTIONAL)= Μεταβλητή που καθορίζει τον τρόπο που διαχωρίζονται τα δεδομένα για Βαθμονόμηση/Επαλήθευση | 0 = Βαθμονόμηση σε ολόκληρη την χρονοσειρά, 1 = Βαθμονόμηση για μονά έτη, 2 = Βαθμονόμηση για ζυγά έτη, 3 = Βαθμονόμηση για μονά έτη & μόνο υγρούς μήνες, 4 = Βαθμονόμηση για ζυγά έτη & μόνο υγρούς μήνες
             13) Time_Array (OPTIONAL) = NumPy Array που εμπεριέχει τις ημερομηνίες της χρονοσειράς
             14) Options (OPTIONAL) = Λεξικό που περιέχει τις ρυθμίσεις των παραμέτρων της ε-NSGAII με την εξής μορφή: {"ε_values": x0, "Population_Size" : x1,"Iniaital_Pop_Generator": x2, "Selector": x3, "Variator": x4, "Max_Evaluations": x5, "Max_Connected_Runs": x6, "Delta_Improvement": x7,  "Stagnant_Run_Tolerance": x8}
             15) Test_Mode(OPTIONAL) = Εάν οριστεί ως 1 τότε αγνοούνται τα άλλα δεδομένα και τρέχει το default testing suite προβλημάτων, εαν οριστεί ίσο με 0 τότε μπορεί να βαθμονομήσει κανονικά το υδρολογικό μοντέλο
      OUTPUTS:1) Optimal_Parameters = NumPy Array με Λεξικά με τα ίδια keys με Active_Parameters που εμπεριέχει τις βελτιστοποιημένες παραμέτρους για κάθε Pareto Optimal λύση(ε-dominance archive)
              2) Goal_Function_Score = NumPy Array με Λίστες που θα περιέχουν ως Scalar τις τιμές των στοχικ΄ων συναρτήσεων για κάθε Pareto Optimal λύση (ε-dominance archive)
              3) Final_Archive csv = Αρχείο .csv που δείχνει τις τιμές των στοιχκών συναρτήσεων και τις παραμέτρους για κάθε Pareto Optimal λύση (ε-dominance archive) στο τέλος της διαδικασίας βελτιστοπόιησης
              4) Progress_Archive_csv = Αρχείο .csv που δείχνει τις τιμές των στοιχκών συναρτήσεων και τις παραμέτρους για κάθε Pareto Optimal λύση (ε-dominance archive) για όλη την διαδικασία βελτιστοποίησης
              5) Progress_Population_csv = Αρχείο .csv που περιέχει κάθε τιμή παραμέτρων και στοχικών συναρτήσεων κατά την διάρκεια της βελτιστοποίησης
              5) Final_Archive_Path = String με το ακριβές path που αποθηκεύτηκε το Final_Archive_csv
              6) Progress_Archive_Path = String με το ακριβές path που αποθηκεύτηκε το Progress_Archive_csv
              7) Progress_Population_Path = String με το ακριβές path που αποθηκεύτηκε το Progress_Population_csv'''
     
    #===ΒΙΒΛΙΟΘΗΚΕΣ===
    #---Βασικές Βιβλιοθήκες---
     import os as os
     import numpy as np 
     import platypus as pl
     from platypus import EpsNSGAII, Real
     import datetime as dt
     import matplotlib.pyplot as plt
     import random
     import pandas as pd
     #---Δικές μου βιβλιοθήκες---
     import Misc_Functions as Misc
     import Zygos as Zyg
     import Goal_Functions as GF

     #Κύριο Script
     if Test_Mode == 0:

        #1)Υπολογίσμός στοιχείων για αρχικοποίηση της κλάσης
        Number_of_Objectives = len(Goal_Functions)
        _x1 = []
        for name, value in Active_Parameters.items():
            if value == 1:
                _x1.append(name)
            else:pass
        Optimization_Parameter_Names = _x1[:-2]
        Number_of_Parameters = len(Optimization_Parameter_Names)

        #2)Έλεγχος Ρυθμίσεων Βελτιστοποίησης
        #Λεξικά με default τιμές ε-values ανά στοχική/μεταβλητή
        Def_Epsil_Q = {"NSE": 0.001,"NSEsqrt": 0.001,"KGE": 0.001, "RMSE": 1,"ubRMSE":1,"NRMSE":1,"Correlation_Coefficient":0.001}
        Def_Epsil_SM = {"NSE": 0.001,"NSEsqrt": 0.001,"KGE": 0.001, "RMSE": 1,"ubRMSE":1,"NRMSE":1,"Correlation_Coefficient":0.001}
        Def_Epsil_ET = {"NSE": 0.001,"NSEsqrt": 0.01,"KGE": 0.001, "RMSE": 1,"ubRMSE":1,"NRMSE":1,"Correlation_Coefficient":0.001}
        Def_Epsil_ET_Ratio = {"NSE": 0.001,"NSEsqrt": 0.001,"KGE": 0.001, "RMSE": 1,"ubRMSE":1,"NRMSE":1,"Correlation_Coefficient":0.001}
        Def_Epsil_List = [Def_Epsil_Q, Def_Epsil_SM, Def_Epsil_ET, Def_Epsil_ET_Ratio]

        def Make_Def_Options(Goal_Functions, Variables, Def_Epsil, ET_Ratios):
             '''Βοηθητικό Function που φτιάχνει το Def_Options λεξικό βάσει του συνδυασμού στοχικών συναρτήσεων και μεταβλητών προς βαθμονόμηση'''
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
                       print("Το Variable μπορεί να είναι μόνο: Q, SM ή ET & Το ET_Ratio 0 ή 1")

             Def_Options = {"ε_values": _epsilons, #Λίστα με float που δίνουν το κατώφλι ε για κάθε κριτήριο
            "Population_Size" : 50,
            "Iniaital_Pop_Generator": pl.RandomGenerator(),
            "Selector": pl.TournamentSelector(2),
            "Variator": pl.CompoundOperator(pl.SBX(0.9, 20), pl.PM(1/Number_of_Parameters, 20)),
            "Max_Evaluations": 500000,
            "Max_Connected_Runs": 2000, 
            "Delta_Improvement": 0.01, #Ποσοστιαία βελτίωση αριθμού/τιμής λύσεων στο ε-archive για τερματισμό
            "Stagnant_Run_Tolerance": 20} #Αριθμός διαδοχικών run οπου η βελτίωση είναι μικρότερη του Delta_Improvement ώστε να επέλθει τερματισμός
             return Def_Options
        #Δημιουργία Def_Options
        Def_Options = Make_Def_Options(Goal_Functions, Variables, Def_Epsil_List, ET_Ratios)
        #Έλεγχος για Merge με λεξικό options
        if Options == 0:
            Used_Options = Def_Options
        elif type(Options) == dict:
            Used_Options = Misc.Dictionary_Merge(Def_Options, Options)
        else: raise ValueError("Το λεξικό options δεν είχε κατάλληλη μορφή, δες περιγραφή function")

        #3)Ορισμός του Wrapper κατά Platypus
        def Wrapper_Squared(Param_Vector):
            Parameters = dict(zip(Optimization_Parameter_Names, Param_Vector))
            Parameters["S0"] = Default_Parameters["S0"]
            Parameters["Y0"] = Default_Parameters["Y0"]
            Scores = Wrapper_Function(Goal_Functions, Input_TS, Evaluation_TS, Parameters, Active_Parameters, Default_Parameters, Variables, ET_Ratios, Alternating, Time_Array)
            return Scores
  
        #4)Ορισμός προβλήματος πολυκρητηριακής βελτιστοποίησης
        class Optimization_Problem_MO(pl.Problem):
            def __init__(self):
                 super().__init__(Number_of_Parameters, Number_of_Objectives, 0, Wrapper_Squared) #Αριθμός παραμέτρων, κριτηρίων, περιορισμών, συνάρτησης αξιολόγησης(Wrapper)
                 for i, par in enumerate(Optimization_Parameter_Names):
                    self.types[i] = Real(Parameter_Ranges[par][1][0], Parameter_Ranges[par][1][1]) #Ορισμός LB, UB με δυναμικό τρόπο για διαφορετικούς συνδυασμούς παραμέτρων
                 for i, opt in enumerate(Max_or_Mins):
                      if opt == -1: #Μεγιστοποίηση
                           self.directions[i] = pl.Direction.MAXIMIZE
                      elif opt == 1: #Ελαχιστοποίηση
                           self.directions[i] = pl.Direction.MINIMIZE
                      else: raise ValueError("Η τιμή του ορίσματος Max_or_Min μπορεί να είναι είτε 1 για ελαχιστοποίηση είτε -1 για Μεγιστοποίηση\n")

        #5)Extensions ώστε ε-NSGAII να έρθει πιο κοντά στην μορφή των Kollat & Reed (2005)
        class Original_Continuation(pl.AdaptiveTimeContinuationExtension):
             def __init__(self,window_size=100, max_window_size=1000, population_ratio=4.0, min_population_size=50, max_population_size=10000,archive_fraction=0.25):
                super().__init__(window_size=window_size,max_window_size=max_window_size,population_ratio=population_ratio,min_population_size=min_population_size,max_population_size=max_population_size )
                self.archive_fraction = archive_fraction

             def Original_Restart(self, algorithm): #Ορίζει το μέγεθος της επόμενης γενιάς ως: Polpulation_Ratio * Αριθμός στοιχείων ε-archive και θέτει ως 25% των καινούργιων λύσεων απο το archive και 75% νέες τυχαίες
                Archive = list(algorithm.archive)
                if len(Archive) == 0:
                     return
                New_Pop_Size = int(self.population_ratio*len(Archive))
                New_Pop_Size = max(New_Pop_Size, self.min_population_size)
                New_Pop_Size = min(New_Pop_Size, self.max_population_size)
                #Λύσεις απο Archive
                Number_of_Archive_Solutions = int(self.archive_fraction*New_Pop_Size)
                Number_of_Archive_Solutions = min(Number_of_Archive_Solutions, len(Archive))
                population = random.sample(Archive, Number_of_Archive_Solutions)
                #Νέες τυχαίες λύσεις
                Number_of_Random_Solutions = New_Pop_Size - len(population)
                Random_Solutions = [algorithm.generator.generate(algorithm.problem) for _ in range(Number_of_Random_Solutions)]
                algorithm.evaluate_all(Random_Solutions)
                population.extend(Random_Solutions)
                #Ενημέρωση του Archive
                algorithm.archive.extend(Random_Solutions)
                algorithm.population = population
                algorithm.population_size = len(population)
                self.last_restart = self.iteration
       
        
        #6)Τρέξιμο προβήματος
        problem = Optimization_Problem_MO()
        algorithm = EpsNSGAII(problem, epsilons =Used_Options["ε_values"],population_size =Used_Options["Population_Size"],generator =Used_Options["Iniaital_Pop_Generator"],selector =Used_Options["Selector"], variator =Used_Options["Variator"])
        algorithm.remove_extension(pl.AdaptiveTimeContinuationExtension)
        Custom_Continuation = Original_Continuation(window_size=100, max_window_size=1000, population_ratio=4.0, min_population_size=50, max_population_size=10000,archive_fraction=0.25)
        algorithm.add_extension(Custom_Continuation)

        #Προσθήκη λογικής Connected Runs(Πρακτικά, ενα κριτήριο τερματισμού που ελέγχει την σχετική βελτίωση του archive ως προς τον αριθμό λύσεων και στην πρόοδο αυτών σε διαδοχικά runs)
        _stagnant_runs = 0 #Counter διαδοχικών stagnant runs
        _previous_archive_size = 0 #Βοηθητική μεταβλητή για αρχικοποίηση
        _previous_improvement = 0
        _max = Used_Options["Max_Evaluations"]
        _conn_max = Used_Options["Max_Connected_Runs"]
        _stag_tol = Used_Options["Stagnant_Run_Tolerance"]
        _delta = Used_Options["Delta_Improvement"]
        #Μεταβηλτές για Logging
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
                    #Αρχικοποίηση | Επανεκίνηση βοηθητικών μεταβλητών
                    _arc_par = [] #Βοηθητική μεταβλητή που κρατά σαν λίστα τις τιμές των παραμέτρων και τον αριθμό iteration για κάθε solution του Archive_State
                    _arc_obj = [] ##Βοηθητική μεταβλητή που κρατά σαν λίστα τις τιμές των στοχικών συναρτήσεων και τον αριθμό iteration για κάθε solution του Archive_State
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
                    #Αρχικοποίηση | Επανεκίνηση βοηθητικών μεταβλητών
                    _pop_par = [] #Βοηθητική μεταβλητή που κρατά σαν λίστα τις τιμές των παραμέτρων και τον αριθμό iteration για κάθε solution του Population_State
                    _pop_obj = [] ##Βοηθητική μεταβλητή που κρατά σαν λίστα τις τιμές των στοχικών συναρτήσεων και τον αριθμό iteration για κάθε solution του Population_State
                    for x in solution.variables:
                         _pop_par.append(x)
                    _pop_par.append(Algorithm_Iteration)
                    Population_Parameters.append( _pop_par)
                    for y in solution.objectives:
                         _pop_obj.append(y)
                    _pop_obj.append(Algorithm_Iteration)
                    Population_Objectives.append(_pop_obj)

          #Έλεγχος Βελτίωσης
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

        #7)Αποτελέσματα
        print("==================")
        print("==================")
        print("ΤΕΛΟΣ ΒΑΘΜΟΝΟΜΗΣΗΣ\n")
        print("Διαγνωστικά\n")
        print(f"Το αρχείο περιείχε {len(list(algorithm.archive))} λύσεις")
        print(f"Ο τελικός πληθυσμός αποτελούταν από {len(list(algorithm.population))} λύσεις")
        print(f"Στο connected run {Connected_Run_Counter} εκτελέστηκαν {algorithm.nfe}/{_max} επαναλήψεις. Υπήρξαν {_stagnant_runs}\{_stag_tol} runs χωρίς βελτίωση")
        _opt_par_dict_list = [] #Βοηθητική μεταβλητή που κρατά λίστα λεξικών των παραμέτρων με τις Pareto Optimal λύσεις
        _opt_obj_list = [] #Βοηθητική μεταβλητή που κρατά λίστα των λιστών των στοχικών συνατήσεων με τις Pareto Optimal λύσεις
        for i, solution in enumerate(algorithm.archive):
             print("==================")
             print(f"Λύση {i+1}\n")
             _opt_par_val = [] #Βοηθητική μεταβλητή που κρατά τις τιμές κάθε ξεχωριστής παραμέτρου για κάθε Pareto Optimal λύση
             _opt_obj = [] #Βοηθητική μεταβλητή που κρατά τις τιμές των στοχικών συναρτήσεων για κάθε Pareto Optimal λύση
             for name, value in zip(Optimization_Parameter_Names, solution.variables):
                  print(f"Παράμετρος {name}: {value}")
                  _opt_par_val.append(value)
             _opt_var_dict = dict(zip(Optimization_Parameter_Names, _opt_par_val)) #Βοηθητική μεταβλητή που κρατά ως λεξικό τα ονόματα και τις τιμές των παραμέτρων για κάθε Pareto Optimal λύση
             _opt_par_dict_list.append(_opt_var_dict)  
             print("\n")
             for i, obj in enumerate(Goal_Functions):
                  print(f"Η στοιχκή {obj.__name__} είχε τιμή: {solution.objectives[i]}")
                  _opt_obj.append(solution.objectives[i])
             _opt_obj_list.append(_opt_obj)
             
        #Δημιουργία των Output
        Optimal_Parameters = np.array(_opt_par_dict_list, dtype=object)
        Goal_Function_Score = np.array(_opt_obj_list)

        #8)Εκτύπωση δεδομένων σε .csv και return
        print(Optimal_Parameters)
        print(Goal_Function_Score)
        Obj_Func_Headers = [f"{x.__name__}_{i+1}" for i, x in enumerate(Goal_Functions)]

        #ε-dominance archive !!!!!!!!! FA = FINAL ARCHIVE, PA = PROGRESS ARCHIVE, PP = PROGRESS POPULATION
        Archive_Obj_dataframe = pd.DataFrame(Goal_Function_Score, columns = Obj_Func_Headers)
        Archive_Param_dataframe = pd.DataFrame(list(Optimal_Parameters), columns = Optimization_Parameter_Names)
        Archive_Dataframe = pd.merge(Archive_Param_dataframe, Archive_Obj_dataframe, how = "outer",on = None, left_index = True, right_index = True)
        Database_Path = r"D:\Diplomatikh\Optimization\e_NSGAII"
        Timestamp = str(dt.datetime.now()).replace(":","_")
        File_Name_FA = f"FA_{Subfix}_{Timestamp}.csv"
        Final_Archive_Path = os.path.join(Database_Path, File_Name_FA)
        Archive_Dataframe.to_csv(Final_Archive_Path, encoding = "utf-8-sig")

        #Πλήρης πρόοδος Archive
        Obj_Func_Headers.append("Iteration")
        Param_Headers = Optimization_Parameter_Names
        Param_Headers.append("Iteration")
        #Δημιουργία pd.DataFrame και εκτύπωση
        Archive_Prog_Obj_Dataframe = pd.DataFrame(np.array(Archive_Objectives), columns = Obj_Func_Headers)
        Archive_Prog_Param_Dataframe = pd.DataFrame(np.array(Archive_Parameters), columns = Param_Headers)
        Archive_Progress_Dataframe = pd.merge(Archive_Prog_Param_Dataframe, Archive_Prog_Obj_Dataframe, how = "outer",on = None, left_index = True, right_index = True)
        File_Name_PA = f"PA_{Subfix}_{Timestamp}.csv"
        Progress_Archive_Path = os.path.join(Database_Path, File_Name_PA)
        Archive_Progress_Dataframe.to_csv(Progress_Archive_Path, encoding = "utf-8-sig")

        #Πλήρης Πρόοδος Πληθυσμού
        Population_Prog_Obj_Dataframe = pd.DataFrame(np.array(Population_Objectives) ,columns = Obj_Func_Headers)
        Population_Prog_Param_Dataframe = pd.DataFrame(np.array(Population_Parameters), columns = Param_Headers)
        Population_Progress_Dataframe = pd.merge(Population_Prog_Param_Dataframe, Population_Prog_Obj_Dataframe,how = "outer",on = None, left_index = True, right_index = True)
        File_Name_PP = f"PP_{Subfix}_{Timestamp}.csv"
        Progress_Population_Path = os.path.join(Database_Path, File_Name_PP)
        Population_Progress_Dataframe.to_csv(Progress_Population_Path, encoding = "utf-8-sig")

        return Optimal_Parameters, Goal_Function_Score, Final_Archive_Path, Progress_Archive_Path, Progress_Population_Path
     
     if Test_Mode:
          '''!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!!
          #Προβλήματα:
          # 1)ZDT4-Έλεγχος για Local Minima | 10 Variables & 2 Objectives | Optim: 0 <= x1 <= 1, xi = 0 \ f1 = x1, f2 = 1 - sqrt(f1)
            2)DTLZ7-Έλεγχος για cluster πληθυσμών σε διαφορετικές περιοχές | 19 Variables & 2 Objectives | Optim: xi = 0 \ f1 = x1, f2 = 4 - f1(1+sin(3πf1))
            3)DTLZ4-Έλεγχος για ικανότητα διατήρησης ποιότητας λύσεων | 9 Variables, 2 Objectives & alpha = 100 | Optim: xi = 0.5 \ sum(fi^2) = 1
            4)WFG1-Έλεγχος απόδοσης για δύσκολο πρόβλημα | 11 Variable & 10 Objectives | Ομαλό Pareto Front'''
          

        #1)Extensions ώστε ε-NSGAII να έρθει πιο κοντά στην μορφή των Kollat & Reed (2005)
          class Original_Continuation(pl.AdaptiveTimeContinuationExtension):
             def __init__(self,window_size=100, max_window_size=1000, population_ratio=4.0, min_population_size=50, max_population_size=10000,archive_fraction=0.25):
                super().__init__(window_size=window_size,max_window_size=max_window_size,population_ratio=population_ratio,min_population_size=min_population_size,max_population_size=max_population_size )
                self.archive_fraction = archive_fraction

             def Original_Restart(self, algorithm): #Ορίζει το μέγεθος της επόμενης γενιάς ως: Polpulation_Ratio * Αριθμός στοιχείων ε-archive και θέτει ως 25% των καινούργιων λύσεων απο το archive και 75% νέες τυχαίες
                Archive = list(algorithm.archive)
                if len(Archive) == 0:
                     return
                New_Pop_Size = int(self.population_ratio*len(Archive))
                New_Pop_Size = max(New_Pop_Size, self.min_population_size)
                New_Pop_Size = min(New_Pop_Size, self.max_population_size)
                #Λύσεις απο Archive
                Number_of_Archive_Solutions = int(self.archive_fraction*New_Pop_Size)
                Number_of_Archive_Solutions = min(Number_of_Archive_Solutions, len(Archive))
                population = random.sample(Archive, Number_of_Archive_Solutions)
                #Νέες τυχαίες λύσεις
                Number_of_Random_Solutions = New_Pop_Size - len(population)
                Random_Solutions = [algorithm.generator.generate(algorithm.problem) for _ in range(Number_of_Random_Solutions)]
                algorithm.evaluate_all(Random_Solutions)
                population.extend(Random_Solutions)
                #Ενημέρωση του Archive
                algorithm.archive.extend(Random_Solutions)
                algorithm.population = population
                algorithm.population_size = len(population)
                self.last_restart = self.iteration

        #2)Δημιουργία "πραγματικών" Pareto Front
          def Pareto_Fronts(problem): #Function που γυρνά το "πραγματικό" Pareto Front που αντιστοιχεί στο πρόβλημα που κρατά η μεταβλητή problem. Τα front των DTLZ7 και WFG1 προήλθαν από λύση του αλγορίθμου για 50 stagnant runs και 50.000.000 Maximum Evaluations
               problem_name = type(problem).__name__
               if problem_name == "ZDT4":
                    f1 = np.linspace(0,1,1000)
                    f2 = 1- np.sqrt(f1)
                    Pareto_Front = [f1, f2]
                    return Pareto_Front
               elif problem_name == "DTLZ7":
                    Obj = pd.read_csv(r"D:\Diplomatikh\Optimization\e_NSGAII\Test_Suite\Pareto_Fronts_DTLZ7.csv")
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
                    Obj = pd.read_csv(r"D:\Diplomatikh\Optimization\e_NSGAII\Test_Suite\Pareto_Fronts_WFG1.csv")
                    f1 = Obj["obj1"]
                    f2 = Obj["obj2"]
                    Pareto_Front = [f1, f2]
                    return Pareto_Front
 
               else: raise ValueError("Δεν υπάρχει πρόβλημα με το συγκεκριμένο όνομα")
 
        
        #3)Τρέξιμο προβήματος
          Problems = [pl.problems.ZDT4(), pl.problems.DTLZ7(), pl.problems.DTLZ4(), pl.problems.WFG1()]
          for i, problem in enumerate(Problems):

               #Βασικά Στοιχεία
               Number_of_Parameters = problem.nvars
               #Δημιουργία Def_Options
               Def_Options = {"ε_values": [0.01]*problem.nobjs, #Λίστα με float που δίνουν το κατώφλι ε για κάθε κριτήριο
               "Population_Size" : 50,
               "Iniaital_Pop_Generator": pl.RandomGenerator(),
               "Selector": pl.TournamentSelector(2),
               "Variator": pl.CompoundOperator(pl.SBX(0.9, 20), pl.PM(1/Number_of_Parameters, 20)),
               "Max_Evaluations": 500000,
               "Max_Connected_Runs": 2000, 
               "Delta_Improvement": 0.01, #Ποσοστιαία βελτίωση αριθμού/τιμής λύσεων στο ε-archive για τερματισμό
               "Stagnant_Run_Tolerance": 20} #Αριθμός διαδοχικών run οπου η βελτίωση είναι μικρότερη του Delta_Improvement ώστε να επέλθει τερματισμός
               #Δημιουργία Def_Options
               #Έλεγχος για Merge με λεξικό options
               if Options == 0:
                    Used_Options = Def_Options
               elif type(Options) == dict:
                    Used_Options = Misc.Dictionary_Merge(Def_Options, Options)
               else: raise ValueError("Το λεξικό options δεν είχε κατάλληλη μορφή, δες περιγραφή function")
               algorithm = EpsNSGAII(problem, epsilons =Used_Options["ε_values"],population_size =Used_Options["Population_Size"],generator =Used_Options["Iniaital_Pop_Generator"],selector =Used_Options["Selector"], variator =Used_Options["Variator"])
               algorithm.remove_extension(pl.AdaptiveTimeContinuationExtension)
               Custom_Continuation = Original_Continuation(window_size=100, max_window_size=1000, population_ratio=4.0, min_population_size=50, max_population_size=10000,archive_fraction=0.25)
               algorithm.add_extension(Custom_Continuation)

          #Προσθήκη λογικής Connected Runs(Πρακτικά, ενα κριτήριο τερματισμού που ελέγχει την σχετική βελτίωση του archive ως προς τον αριθμό λύσεων και στην πρόοδο αυτών σε διαδοχικά runs)
               _stagnant_runs = 0 #Counter διαδοχικών stagnant runs
               _previous_archive_size = 0 #Βοηθητική μεταβλητή για αρχικοποίηση
               _previous_improvement = 0
               _max = Used_Options["Max_Evaluations"]
               _conn_max = Used_Options["Max_Connected_Runs"]
               _stag_tol = Used_Options["Stagnant_Run_Tolerance"]
               _delta = Used_Options["Delta_Improvement"]
          #Μεταβηλτές για Logging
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
                              #Αρχικοποίηση | Επανεκίνηση βοηθητικών μεταβλητών
                              _arc_par = [] #Βοηθητική μεταβλητή που κρατά σαν λίστα τις τιμές των παραμέτρων και τον αριθμό iteration για κάθε solution του Archive_State
                              _arc_obj = [] ##Βοηθητική μεταβλητή που κρατά σαν λίστα τις τιμές των στοχικών συναρτήσεων και τον αριθμό iteration για κάθε solution του Archive_State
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
                              #Αρχικοποίηση | Επανεκίνηση βοηθητικών μεταβλητών
                              _pop_par = [] #Βοηθητική μεταβλητή που κρατά σαν λίστα τις τιμές των παραμέτρων και τον αριθμό iteration για κάθε solution του Population_State
                              _pop_obj = [] ##Βοηθητική μεταβλητή που κρατά σαν λίστα τις τιμές των στοχικών συναρτήσεων και τον αριθμό iteration για κάθε solution του Population_State
                              for x in solution.variables:
                                   _pop_par.append(x)
                              _pop_par.append(Algorithm_Iteration)
                              Population_Parameters.append( _pop_par)
                              for y in solution.objectives:
                                   _pop_obj.append(y)
                              _pop_obj.append(Algorithm_Iteration)
                              Population_Objectives.append(_pop_obj)

                    #Έλεγχος Βελτίωσης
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

               #3)Αποτελέσματα
               '''Archive = algorithm.archive
               Objectives = []
               for solution in Archive:
                    temp = []
                    for obj in solution.objectives:
                         temp.append(obj)
                    Objectives.append(temp)
               Path = r"D:\Diplomatikh\Optimization\e_NSGAII\Test_Suite"
               Name = f"New_{type(problem).__name__}.csv"
               Full_Name = os.path.join(Path, Name)
               Objectives_df = pd.DataFrame(np.array(Objectives), columns = ["obj1", "obj2"])
               Objectives_df.to_csv(Full_Name, encoding = "utf-8-sig")'''

               print("==================")
               print("==================")
               print("ΤΕΛΟΣ ΒΑΘΜΟΝΟΜΗΣΗΣ\n")
               print(f"ΠΡΟΒΛΗΜΑ: {type(problem).__name__}")
               print("Διαγνωστικά\n")
               print(f"Το αρχείο περιείχε {len(list(algorithm.archive))} λύσεις")
               print(f"Ο τελικός πληθυσμός αποτελούταν από {len(list(algorithm.population))} λύσεις")
               print(f"Στο connected run {Connected_Run_Counter} εκτελέστηκαν {algorithm.nfe}/{_max} επαναλήψεις. Υπήρξαν {_stagnant_runs}\{_stag_tol} runs χωρίς βελτίωση")
               for solution in algorithm.archive:
                    for i, value in enumerate(solution.variables):
                         print(f"Παράμετρος {i}: {value}")
                    for j, score in enumerate(solution.objectives):
                         print(f"Στοχική F{j}: {score}")
               print("Διαγνωστικά\n")
               print(f"Το αρχείο περιείχε {len(list(algorithm.archive))} λύσεις")
               print(f"Ο τελικός πληθυσμός αποτελούταν από {len(list(algorithm.population))} λύσεις")
               print(f"Στο connected run {Connected_Run_Counter} εκτελέστηκαν {algorithm.nfe}/{_max} επαναλήψεις. Υπήρξαν {_stagnant_runs}\{_stag_tol} runs χωρίς βελτίωση")
               
               #4)Εκτύπωση Plots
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


        
        



