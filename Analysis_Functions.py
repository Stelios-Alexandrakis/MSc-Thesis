'''Αυτό το .py περιέχει συναρτήσεις για Ανάλυση Ευαισθησίας(SA) κατά Morris, eFAST και Density-Based\GLUE
 καθώς και για Ανάλυση Αβεβαιότητας(UA) με Latin Hyperbube Sampler'''

def Morris_SA(Wrapper_Function, Goal_Function, Input_TS, Evaluation_TS, Parameter_Ranges, Active_Parameters, Default_Parameters, Variable, Subfix, ET_Ratio = 0, Options = 0):
    '''Function που εκτελεί ανάλυση ευαισθησίας κατά Morris μέσω SALib. Η ευαισθησία των παραμέτρων αποδίδεται απο την μέση τιμή και την τυπική απόκλιση των
       αποτελεσμάτων λόγω μεταβολής των τιμών τους. Μέθοδος Βασισμένη στην δουλεία των Morris (1991), Campolongo et al (2007) & Ruano et al (2012). Σχεδιασμένη για την χρήση μίας στοχικής συνάρτησης
       INPUTS: 1) Wrapper_Funciton = Το Wrapper function που θα χρησιμοποιηθεί για την βελτιστοποίηση (δες Zygos.py),
               2) Goal_Function = Το Goal Function που θα χρησιμοποιήσει το wrapper (δες Goal_Functions.py)
               3) Input_TS = Numpy Array της μορφής(rows) | Precipitaion_TS/PET_TS/Irrigation_TS(Optional)
               4) Evaluation_TS = Numpy Array της μορφής(rows) | Qobs_TS/SM_TS/ETA_TS
               5) Parameter_Ranges = Λεξικό της μορφής: {Όνομα Παραμέτρου: (Κατανομή, (Κάτω Όριο, Πάνω Όριο))}
               6) Active_Parameters = Λεξικό που δείχνει ποιές παράμετροι είναι ενεργές της μορφής | ε:0, κ:1 | 0=Ανενεργή, 1=Ενεργή
               7) Default_Parameters = Λεξικό που εμπεριέχει τις default τιμές των παραμέτρων του μοντέλου (Και για τις 9 & Αρχικές συνθήκες)
               8) Variable = String που καθορίζει ποιά είναι η μεταβλητή βάσει της οποίας θα γίνει η βαθμονόμηση |"Q"=Απορροή, "SM" = Εδαφική Υγρασία, "ET"=Πραγματική Εξατμισοδιαπνοή
               9) Subfix = Κάποιο string που να χαρακτηρίζει το optimization run
               10) ET_Ratio (OPTIONAL) = Εάν οριστεί ως 1 τότε υπολογίζεται ο λόγος ETA/PET για observed και simulated δεδομένα μέσω ET_Ratio από Misc_Functions.py. Για τιμή 1 default βαθμονόμηση για ET_Ratio |1=Ενεργό, 0=Ανενεργό
               11) Options (OPTIONAL) = Λεξικό που περιέχει τις ρυθμίσεις των παραμέτρων της μεθόδου με την εξής μορφή:{"Number_of_Trajectories": x1, "Number_of_Grid_Levels": x2, "Optimal_Trajectories": x3,  "Local_Optimization": True or False }
       OUTPUTS:1) Samples_csv = Αρχείο .csv με τα τις τιμές των παραμέτρων και της στοχικής για κάθε Trajectory
               2) Results_csv = Αρχείο .csv με τις τιμές των στατιστικών μ*, CI(μ*), σ της κάθε παραμέτρου
               3) Morris_plot = Scatter plot των ενεργών παραμέτρων στους άξονες μ* και σ
               4) Samples_Path = String που περιέχει το ακριβές path που αποθηκεύτηκε το Samples_csv
               5) Results_Path = String που περιέχει το ακριβές path που αποθηκεύτηκε το Results_csv'''
                
    #===ΒΙΒΛΙΟΘΗΚΕΣ===
    #---Βασικές Βιβλιοθήκες---
    import os as os
    import numpy as np 
    import pandas as pd
    import datetime as dt
    from SALib.sample import morris as morris_sample
    from SALib.analyze import morris as morris_analyze
    import matplotlib.pyplot as plt
    #---Δικές μου βιβλιοθήκες---
    import Misc_Functions as Misc
    import Zygos as Zyg
    import Goal_Functions as GF 

    #Κύριο Script
    #1)Έλεγχος Ενεργών Παραμέτρων-Βασικά Στοιχεία
    Sens_Analysis_Parameter_Names = []
    for name, value in Active_Parameters.items():
        if value == 1:
            Sens_Analysis_Parameter_Names.append(name)
        else:pass
    N_Param = len([x for x in Sens_Analysis_Parameter_Names])
    Active_Parameter_Ranges = {} #Κρατά τα όρια δειγματοληψίας παραμέτρων μόνο για τις ενεργές παραμέτρους
    for name in Sens_Analysis_Parameter_Names:
        Active_Parameter_Ranges[name] = Parameter_Ranges[name]

    #2)Έλεγχος Options Ανάλυσης Ευαισθησίας
    Def_Options = {
        "Number_of_Trajectories": 100,
        "Number_of_Grid_Levels" : 8,
        "Optimal_Trajectories" : 40,
        "Local_Optimization": True,
        } #Χρήση τοπικής βελτιστοποίηση για γρηγορότερη επίλυση δύσκολων προβλημάτων βάσει Ruano et al (2012)
    if Options == 0:
        Used_Options = Def_Options
    elif type(Options) == dict:
        Used_Options = Misc.Dictionary_Merge(Def_Options, Options)
    else: raise ValueError("Το λεξικό options δεν είχε κατάλληλη μορφή, δες περιγραφή function")

    #3)Δημιουργία Λεξικού "Problem" | {"num_vars": x, "names" :[name_1, name_2], "bounds" : [[LB_1, HB_1], [LB_2, HB_2]]
    problem = {
        "num_vars": N_Param,
        "names": Sens_Analysis_Parameter_Names,
        "bounds": [list(x[1]) for x in list(Active_Parameter_Ranges.values())]}
    
    #4)Δειγματοληψία
    Samples = morris_sample.sample(problem, N = Used_Options["Number_of_Trajectories"], num_levels = Used_Options["Number_of_Grid_Levels"], optimal_trajectories =  Used_Options["Optimal_Trajectories"], local_optimization = Used_Options["Local_Optimization"])
    _x1 = [] #Βοηθητική μεταβλητή με λίστα λεξικών που περιέχουν τις τιμές των παραμέτρων απο το Samples
    for vector in Samples:
                _x1.append(dict(zip(Sens_Analysis_Parameter_Names, vector)))
    Sample_Array = np.array(_x1, dtype=object)
    
    #5)Ανάλυση Ευαισθησίας
    Outputs = [] #Μεταβλητή που κρατάει τις τιμές της στοχικής του Wrapper για κάθε δείγμα
    for i, sample in enumerate(Sample_Array):
        Y = Wrapper_Function(Goal_Function, Input_TS, Evaluation_TS, sample, Active_Parameters, Default_Parameters, Variable, ET_Ratio)
        Outputs.append(Y)
   
    Outputs_array = np.array(Outputs, dtype = float)
    Morris_SA = morris_analyze.analyze(problem, Samples, Outputs_array, scaled = True, print_to_console = True, num_levels = Used_Options["Number_of_Grid_Levels"])

     
    #6)Αποτελέσματα\ Εκτύπωση σε .csv\ Δημιουργία plot
    #Συγκέντρωση δεδομένων-αποτελεσμάτων σε pd.df
    Database_Path = r"D:\Diplomatikh\Sensitivity_Analysis\Morris"
    Timestamp = str(dt.datetime.now()).replace(":","_")
    File_Name_Samples = f"Morris_Samples_{Subfix}_{Timestamp}.csv"
    File_Name_Results = f"Morris_Results_{Subfix}_{Timestamp}.csv"
    Morris_Path_Samples = os.path.join(Database_Path, File_Name_Samples)
    Morris_Path_Results = os.path.join(Database_Path, File_Name_Results)
    #Δείγματα
    Samples_df = pd.DataFrame(Samples, columns = Sens_Analysis_Parameter_Names)
    Samples_df[Goal_Function.__name__] = Outputs
    Samples_df.to_csv(Morris_Path_Samples, encoding = "utf-8-sig")
    #Σημαντικά στατιστικά στοιχεία
    mu_star = Morris_SA["mu_star"]
    mu_star_conf = Morris_SA["mu_star_conf"]
    sigma = Morris_SA["sigma"]
    Results_df =  pd.DataFrame({
        "Parameter":  Sens_Analysis_Parameter_Names,
        "mu_star": mu_star,
        "mu_star_conf": mu_star_conf,
        "sigma": sigma })
    #Εκτύπωση
    Results_df.to_csv(Morris_Path_Results, encoding = "utf-8-sig")
    #plot
    for i, name in enumerate(Sens_Analysis_Parameter_Names):
        plt.scatter(float(mu_star[i]), float(sigma[i]))
        plt.text(float(mu_star[i]), float(sigma[i]), name, fontsize=9, ha='left', va='bottom')

    plt.xlabel("μ* (Mean Absolute Elementary Effect)")
    plt.ylabel("σ (Standard Deviation of Elementary Effect)")
    plt.title(f"Morris Sensitivity Analysis | {Subfix}")
    plt.grid(True)
    Export_Path = r'D:\Diplomatikh\Sensitivity_Analysis\Morris\Graphs'
    plt.savefig(os.path.join(Export_Path, File_Name_Results.replace(".csv", ".png")))
    plt.close()

    return  Morris_Path_Samples, Morris_Path_Results

def eFAST_SA(Wrapper_Function, Goal_Function, Input_TS, Evaluation_TS, Parameter_Ranges, Active_Parameters, Default_Parameters, Variable, Subfix, ET_Ratio = 0, Options = 0):
    '''Function που εκτελεί ανάλυση ευαισθησίας με την χρήση της Extended Fourier Amplitude Sensitivity Test κατά Saltelli et al (1999) και Cukier et al (1973)
       INPUTS: 1) Wrapper_Funciton = Το Wrapper function που θα χρησιμοποιηθεί για την βελτιστοποίηση (δες Zygos.py),
               2) Goal_Function = Το Goal Function που θα χρησιμοποιήσει το wrapper (δες Goal_Functions.py)
               3) Input_TS = Numpy Array της μορφής(rows) | Precipitaion_TS/PET_TS/Irrigation_TS(Optional)
               4) Evaluation_TS = Numpy Array της μορφής(rows) | Qobs_TS/SM_TS/ETA_TS
               5) Parameter_Ranges = Λεξικό της μορφής: {Όνομα Παραμέτρου: (Κατανομή, (Κάτω Όριο, Πάνω Όριο))}
               6) Active_Parameters = Λεξικό που δείχνει ποιές παράμετροι είναι ενεργές της μορφής | ε:0, κ:1 | 0=Ανενεργή, 1=Ενεργή
               7) Default_Parameters = Λεξικό που εμπεριέχει τις default τιμές των παραμέτρων του μοντέλου (Και για τις 9 & Αρχικές συνθήκες)
               8) Variable = String που καθορίζει ποιά είναι η μεταβλητή βάσει της οποίας θα γίνει η βαθμονόμηση |"Q"=Απορροή, "SM" = Εδαφική Υγρασία, "ET"=Πραγματική Εξατμισοδιαπνοή
               9) Subfix = Κάποιο string που να χαρακτηρίζει το optimization run
               10) ET_Ratio (OPTIONAL) = Εάν οριστεί ως 1 τότε υπολογίζεται ο λόγος ETA/PET για observed και simulated δεδομένα μέσω ET_Ratio από Misc_Functions.py. Για τιμή 1 default βαθμονόμηση για ET_Ratio |1=Ενεργό, 0=Ανενεργό
               11) Options (OPTIONAL) = Λεξικό που περιέχει τις ρυθμίσεις των παραμέτρων της μεθόδου με την εξής μορφή:{"Number_of_Samples": x1, "Number_of_Harmonics": x2}
       OUTPUTS:1) Samples_csv = Αρχείο .csv με τις τιμές των παραμέτρων και της στοχικής για κάθε δείγμα
               2) Indices_csv  = Αρχείο .csv με τις τιμές των δεικών ευαισθησίας κατά Sobol (Sobol' 1993) πρώτης τάξης και ολικοί για κάθε παράμετρο
               3) Indices_Array = NumPy array που περιέχει τους δείκτες ευαισθησίας 1ης τάξης (1η γραμμή) και συνολικής ευαισθησίας (2η γραμμή) για κάθε ενερή παράμετρο του τρξίματος του μοντέλου
               4) Samples_Path = String που περιέχει το ακριβές path που αποθηκεύτηκε το Samples_csv
               5) Indices_Path = String που περιέχει το ακριβές path που αποθηκεύτηκε το Indices_csv'''
                
    #===ΒΙΒΛΙΟΘΗΚΕΣ===
    #---Βασικές Βιβλιοθήκες---
    import os as os
    import numpy as np 
    import pandas as pd
    import datetime as dt
    from SALib.sample import fast_sampler as eFAST_sample
    from SALib.analyze import fast as eFAST_analyze
    #---Δικές μου βιβλιοθήκες---
    import Misc_Functions as Misc
    import Zygos as Zyg
    import Goal_Functions as GF 

     #Κύριο Script
    #1)Έλεγχος Ενεργών Παραμέτρων-Βασικά Στοιχεία
    Sens_Analysis_Parameter_Names = []
    for name, value in Active_Parameters.items():
        if value == 1:
            Sens_Analysis_Parameter_Names.append(name)
        else:pass
    N_Param = len([x for x in Sens_Analysis_Parameter_Names])
    Active_Parameter_Ranges = {} #Κρατά τα όρια δειγματοληψίας παραμέτρων μόνο για τις ενεργές παραμέτρους
    for name in Sens_Analysis_Parameter_Names:
        Active_Parameter_Ranges[name] = Parameter_Ranges[name]

    #2)Έλεγχος Options Ανάλυσης Ευαισθησίας
    N = (1+4*((4)**2)*(1+(N_Param-2)*2))*N_Param #Mara 2009 | N = (1+4M^2(1+(k-2)d))k
    Def_Options = {
        "Number_of_Samples": N,
        "Number_of_Harmonics" : 4} 
    if Options == 0:
        Used_Options = Def_Options
    elif type(Options) == dict:
        Used_Options = Misc.Dictionary_Merge(Def_Options, Options)
    else: raise ValueError("Το λεξικό options δεν είχε κατάλληλη μορφή, δες περιγραφή function")

    #3)Δημιουργία Λεξικού "Problem" | {"num_vars": x, "names" :[name_1, name_2], "bounds" : [[LB_1, HB_1], [LB_2, HB_2]]
    problem = {
        "num_vars": N_Param,
        "names": Sens_Analysis_Parameter_Names,
        "bounds": [list(x[1]) for x in list(Active_Parameter_Ranges.values())]}
    
    #4)Δειγματοληψία
    Samples = eFAST_sample.sample(problem, N = Used_Options["Number_of_Samples"], M = Used_Options["Number_of_Harmonics"])
    _x1 = [] #Βοηθητική μεταβλητή με λίστα λεξικών που περιέχουν τις τιμές των παραμέτρων απο το Samples
    for vector in Samples:
        _x1.append(dict(zip(Sens_Analysis_Parameter_Names, vector)))
    Sample_Array = np.array(_x1, dtype=object)

    #5)Ανάλυση Ευαισθησίας
    Outputs = [] #Μεταβλητή που κρατάει τις τιμές της στοχικής του Wrapper για κάθε δείγμα
    for sample in Sample_Array:
        Y = Wrapper_Function(Goal_Function, Input_TS, Evaluation_TS, sample, Active_Parameters, Default_Parameters, Variable, ET_Ratio)
        Outputs.append(Y)
    Outputs_array = np.array(Outputs, dtype = float)
    eFAST_SA = eFAST_analyze.analyze(problem, Outputs_array, M = Used_Options["Number_of_Harmonics"], print_to_console = True)

    #6)Αποτελέσματα\ Εκτύπωση σε .csv\ Δημιουργία plot
    #Συγκέντρωση δεδομένων-αποτελεσμάτων σε pd.df
    Database_Path = r"D:\Diplomatikh\Sensitivity_Analysis\eFAST"
    Timestamp = str(dt.datetime.now()).replace(":","_")
    File_Name_Samples = f"eFAST_Samples_{Subfix}_{Timestamp}.csv"
    File_Name_Indices= f"eFAST_Indices_{Subfix}_{Timestamp}.csv"
    eFAST_Samples_Path = os.path.join(Database_Path, File_Name_Samples)
    eFAST_Indices_Path = os.path.join(Database_Path, File_Name_Indices)
    #Δείγματα
    Samples_df = pd.DataFrame(Samples, columns = Sens_Analysis_Parameter_Names)
    Samples_df[Goal_Function.__name__] = Outputs
    Samples_df.to_csv(eFAST_Samples_Path, encoding = "utf-8-sig")
    #Δείκτες συνολικής (ST) και πρώτης τάξης ευαισθησίας (S1):
    Indices_Column_Array = np.column_stack([eFAST_SA["S1"], eFAST_SA["ST"], eFAST_SA["S1_conf"], eFAST_SA["ST_conf"]])
    Indices_df = pd.DataFrame(Indices_Column_Array, columns = ["S1", "ST", "S1_conf", "ST_conf"], index = Sens_Analysis_Parameter_Names)
    Indices_df.to_csv(eFAST_Indices_Path, encoding = "utf-8-sig")
    Indices_Array = np.array([eFAST_SA["S1"], eFAST_SA["ST"], eFAST_SA["S1_conf"], eFAST_SA["ST_conf"]])

    return Indices_Array, eFAST_Samples_Path, eFAST_Indices_Path

def RSA_UA(Wrapper_Function, Goal_Function, Input_TS, Evaluation_TS, Time_Array, Parameter_Ranges, Active_Parameters, Default_Parameters, Variable, Subfix, ET_Ratio = 0, Options = 0):
    '''Function που εκτελεί Regional Based Ανάλυση Ευαισθησίας με λογική GLUE (Beven & Binley 1992), όπου ο διαχωρισμός σε behavioural λύσεις γίνεται με την χρήση του κατωφλιού που υπολογίζεται
      βάσει των μέσων μηνιαών τιμών και της επιλεγμένης στοχικής συνάρτησης (Shen et al 2022). Ως δείκτης ευαισθησίας χρησιμοποιείται το Kolmogorov-Smirnov test (KS) (Kolmogorov (1933), Smirnov (1948). Hodges (1958))
       INPUTS: 1) Wrapper_Funciton = Το Wrapper function που θα χρησιμοποιηθεί για την βελτιστοποίηση (δες Zygos.py),
               2) Goal_Function = Το Goal Function που θα χρησιμοποιήσει το wrapper (δες Goal_Functions.py)
               3) Input_TS = Numpy Array της μορφής(rows) | Precipitaion_TS/PET_TS/Irrigation_TS(Optional)
               4) Evaluation_TS = Numpy Array της μορφής(rows) | Qobs_TS/SM_TS/ETA_TS
               5) Time_Array = Numpy Array των ημερομηνιών που χρησιμοποιήθηκαν
               6) Parameter_Ranges = Λεξικό της μορφής: {Όνομα Παραμέτρου: (Κατανομή, (Κάτω Όριο, Πάνω Όριο))}
               7) Active_Parameters = Λεξικό που δείχνει ποιές παράμετροι είναι ενεργές της μορφής | ε:0, κ:1 | 0=Ανενεργή, 1=Ενεργή
               8) Default_Parameters = Λεξικό που εμπεριέχει τις default τιμές των παραμέτρων του μοντέλου (Και για τις 9 & Αρχικές συνθήκες)
               9) Variable = String που καθορίζει ποιά είναι η μεταβλητή βάσει της οποίας θα γίνει η βαθμονόμηση |"Q"=Απορροή, "SM" = Εδαφική Υγρασία, "ET"=Πραγματική Εξατμισοδιαπνοή
               10) Subfix = Κάποιο string που να χαρακτηρίζει το optimization run
               11) ET_Ratio (OPTIONAL) = Εάν οριστεί ως 1 τότε υπολογίζεται ο λόγος ETA/PET για observed και simulated δεδομένα μέσω ET_Ratio από Misc_Functions.py. Για τιμή 1 default βαθμονόμηση για ET_Ratio |1=Ενεργό, 0=Ανενεργό
               12) Options (OPTIONAL) = Λεξικό που περιέχει τις ρυθμίσεις των παραμέτρων της μεθόδου με την εξής μορφή:{"Number_of_Samples": x1}
       OUTPUTS:1) Samples_csv = Αρχείο .csv με τις τιμές όλων των παραμέτρων (τα δέιγματα) απο το LHS και την αντίστοιχη τιμή/τιμές των στοχικών συναρτήσεων τους
               2) Behavioural_csv = Αρχείο .csv με τις τιμές παραμέτρων και στοχικών συναρτήσεων μόνο των Behavioural λύσεων.
               3) Non_Behavioural_csv = Αρχείο .csv με τις τιμές παραμέτρων και στοχικών συναρτήσεων μόνο των μη-Behavioural λύσεων.
               4) Statistics_csv = Αρχείο .csv που περιέχει τις τιμές του KS για κάθε παράμετρο, το p-value καθώς και την τιμή κατώφλι
               5) Behavioural_Parameter_Bounds = Λεξικό με τα άνω και κάτω όρια των τιμών των παραμέτρων που παρατηρήθηακν για behavioural λύσεις απο τα δείγματα του LHS
               6) Samples_Path = String με το ακριβές path που αποθηκεύτηκε το Samples_csv
               7) Behavioural_Path = String με το ακριβές path που αποθηκεύτηκε το Behavioural_csv
               8) Non_Behavioural_Path = String με το ακριβές path που αποθηκεύτηκε το Non_Behavioural_csv'''
               
    
    #===ΒΙΒΛΙΟΘΗΚΕΣ===
    #---Βασικές Βιβλιοθήκες---
    import os as os
    import numpy as np 
    import pandas as pd
    import datetime as dt
    from SALib.sample import latin
    from scipy.stats import ks_2samp
    #---Δικές μου βιβλιοθήκες---
    import Misc_Functions as Misc
    import Zygos as Zyg
    import Goal_Functions as GF 

     #Κύριο Script
    #1)Έλεγχος Ενεργών Παραμέτρων-Βασικά Στοιχεία
    Sens_Analysis_Parameter_Names = []
    for name, value in Active_Parameters.items():
        if value == 1:
            Sens_Analysis_Parameter_Names.append(name)
        else:pass
    N_Param = len([x for x in Sens_Analysis_Parameter_Names])
    Active_Parameter_Ranges = {} #Κρατά τα όρια δειγματοληψίας παραμέτρων μόνο για τις ενεργές παραμέτρους
    for name in Sens_Analysis_Parameter_Names:
        Active_Parameter_Ranges[name] = Parameter_Ranges[name]

    #2)Έλεγχος Options LHS
    N = 200000
    Def_Options = {
        "Number_of_Samples": N} 
    if Options == 0:
        Used_Options = Def_Options
    elif type(Options) == dict:
        Used_Options = Misc.Dictionary_Merge(Def_Options, Options)
    else: raise ValueError("Το λεξικό options δεν είχε κατάλληλη μορφή, δες περιγραφή function")

    #3)Δημιουργία Λεξικού "Problem" | {"num_vars": x, "names" :[name_1, name_2], "bounds" : [[LB_1, HB_1], [LB_2, HB_2]]
    problem = {
        "num_vars": N_Param,
        "names": Sens_Analysis_Parameter_Names,
        "bounds": [list(x[1]) for x in list(Active_Parameter_Ranges.values())]}
    
    #4)Δειγματοληψία
    Samples = latin.sample(problem, N = Used_Options["Number_of_Samples"])
    _x1 = [] #Βοηθητική μεταβλητή με λίστα λεξικών που περιέχουν τις τιμές των παραμέτρων απο το Samples
    for vector in Samples:
        _x1.append(dict(zip(Sens_Analysis_Parameter_Names, vector)))
    Sample_Array = np.array(_x1, dtype=object)

    #5)Βοηθητικές συναρτήσεις
    #A)Υπολογισμός τιμής κατωφλιού
    def Ref_Value():
        #1)Επιλογή κατάλληλης χρονοσειράς
        if Variable == "Q":
            TimeSeries = Evaluation_TS[0]
        elif Variable == "SM":
            TimeSeries = Evaluation_TS[1]
        elif Variable == "ET" and ET_Ratio == 1:
            TimeSeries = Misc.ET_Ratio(Input_TS[1], Evaluation_TS[2])
        elif Variable == "ET":
            TimeSeries = Evaluation_TS[2]
        #2)Διαχωρισμός χρονοσειράς σε μήνες
        #Δημιουργία λιστών με μήνες και έτη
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
        #Δημιουργία pd.df οργανωμένο για μήνες και χρόνια
        TS_df = pd.DataFrame(TimeSeries, columns = ["Data"])
        TS_df["Months"] = Months
        TS_df["Years"] = Years
        TS_df = TS_df.pivot(index = "Years", columns = "Months", values = "Data")
        #3)Υπολογισμός μέσων τιμών
        Means = []
        for i in range(1,13):
            Means.append(TS_df[str(i)].mean())
        #4)Δημιουργία χρονοσειράς μέσων τιμών
        TS_length = len(TimeSeries)
        Final_TS = []
        while len(Final_TS) < TS_length:
            for i in Means:
                Final_TS.append(float(i))
        Final_Array = np.array(Final_TS)
        TimeSeries_Array = np.array(TimeSeries, dtype = np.float64)
        #5)Υπολογισμός τιμής κατωφλιού
        Ref_Value = Goal_Function(TimeSeries, Final_Array)

        return Ref_Value
    

    #6)Αποκρίσεις δειγμάτων
    Outputs = [] #Μεταβλητή που κρατάει τις τιμές της στοχικής του Wrapper για κάθε δείγμα
    for sample in Sample_Array:
        Y = Wrapper_Function(Goal_Function, Input_TS, Evaluation_TS, sample, Active_Parameters, Default_Parameters, Variable, ET_Ratio)
        Outputs.append(Y)

    #7)Διαχωρισμός behavioural λύσεων
    #Υπολογισμός τιμής κατωφλιού για behavioural λύσεις
    Reference_Value = Ref_Value()
    #Dataframe όλων των Sample του LHS
    Samples_df = pd.DataFrame(Samples, columns = Sens_Analysis_Parameter_Names)
    Samples_df[Goal_Function.__name__] = Outputs
    #Επιλογή Behavioural λύσεων
    Behavioural_df = Samples_df.query(f"{Goal_Function.__name__} >= @Reference_Value")
    Non_Behavioural_df = Samples_df.query(f"{Goal_Function.__name__} < @Reference_Value")
    #Όρια παραμέτρων βάσει behavioural λύσεων
    _x2 = [] #Βοηθητική μεταβλητή που κρατάει τα tuple των Bounds σαν λίστα
    if len(Behavioural_df)>0:
        for column in Behavioural_df.iloc[:,:-1]:
            _bounds = ("uniform",(min(Behavioural_df[column]), max(Behavioural_df[column])))
            _x2.append(_bounds)
        Behavioural_Parameter_Bounds = dict(zip(Sens_Analysis_Parameter_Names,_x2))
    else:
        Behavioural_Parameter_Bounds = {}

    #8)Ανάλυση ευαισθησίας βάσει KS Statistic
    ks_stats = []
    p_values = []
    for parameter in Sens_Analysis_Parameter_Names:
        _ks = [] #Βοηθητική μεταβλητή που κρατά τα επιμέρους KS statistics
        _p = [] #Βοηθητική μεταβλητή που κρατά τα επιμέρους p-values
        Behav_Param = np.array(Behavioural_df[parameter])
        Non_Behav_Param = np.array(Non_Behavioural_df[parameter])
        KS_Results = ks_2samp(Behav_Param, Non_Behav_Param)
        ks_stats.append([float(KS_Results[0])])
        p_values.append([float(KS_Results[1])])
    

    #Δημιουργία του Pandas Dataframe των στατιστικών
    Ref_Col = [Reference_Value] * len(Sens_Analysis_Parameter_Names)
    Statistics_df = pd.DataFrame(np.column_stack((ks_stats, p_values)), columns = ["KS Statistic", "p-value"], index = Sens_Analysis_Parameter_Names)
    Statistics_df[f"Thresehold {Goal_Function.__name__}"] = Ref_Col

    #9)Εκτύπωση
    Database_Path = r"D:\Diplomatikh\Sensitivity_Analysis\RSA_UA"
    Timestamp = str(dt.datetime.now()).replace(":","_")
    #Ονόματα Αρχείων
    File_Name_Samples = f"Samples_{Subfix}_{Timestamp}.csv"
    File_Name_Behavioural = f"Behavioural_{Subfix}_{Timestamp}.csv"
    File_Name_Non_Behavioural = f"Non_Behavioural_{Subfix}_{Timestamp}.csv"
    File_Name_Statistics = f"Statistics_{Subfix}_{Timestamp}.csv"
    #Ονόματα Path
    Samples_Path = os.path.join(Database_Path, File_Name_Samples)
    Behavioural_Path = os.path.join(Database_Path, File_Name_Behavioural)
    Non_Behavioural_Path = os.path.join(Database_Path, File_Name_Non_Behavioural)
    Statistics_path = os.path.join(Database_Path, File_Name_Statistics)
    Paths = [Samples_Path, Behavioural_Path, Non_Behavioural_Path, Statistics_path]
    dfs = [Samples_df, Behavioural_df, Non_Behavioural_df,  Statistics_df]
    for path, df in zip(Paths, dfs) :
        df.to_csv(path, encoding = "utf-8-sig")
 
    return Behavioural_Parameter_Bounds, Samples_Path, Behavioural_Path, Non_Behavioural_Path, Statistics_path