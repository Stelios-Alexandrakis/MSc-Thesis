'''This .py contains a script for the conceptual hydrological model Zygos for a monthly time step along with its appropriate wrappers for optimization, sensitivity and uncertainty analysis'''

def Zygos(Input_TS, Parameters, Active_Parameters, Default_Parameters):
    '''The conceptual hydrological model Zygos for a monthly time step, with the ability of selective activation of parameters
    INPUTS: 1) Input_TS = Numpy Array structured as (rows) | Precipitaion_TS/PET_TS/Irrigation_TS(Optional)
            2) Parameters = Dictionary containing the parameter names and values of the model (as well as initial conditions)
            3) Active_Parameters = Dictionary showing which parameters are considered active formated as follows | ε:0, κ:1 | 0=Inactive, 1=Active
            4) Default_Parameters = Dictionary containing default values for all parameters and initial conditions
    OUTPUTS:1) Numpy Array with Qsim, SMsim, ETsim
            2) Numpy Array with QD, QS, QI, QB, QOUT
            3) Numpy Array with ED, ES, Ysim'''

    #===LIBRARIES===
    #---Main---
    import numpy as np
    import math as mt
    #---My Libraries---
    import Misc_Functions as Misc

    #=====MAIN SCRIPT=====
    #1)Check Active Parameters
    #Unpack Active_Parameters in local dict
    Parameter_Names = list(Default_Parameters.keys())
    Active_Parameter_Check_Names = []
    for i in Parameter_Names:
        _x1 = f"Check_{i}"
        Active_Parameter_Check_Names.append(_x1)
    Active_Parameter_Check_Values = list(Active_Parameters.values())
    Active_Parameter_Check = {}
    for names, values in zip(Active_Parameter_Check_Names, Active_Parameter_Check_Values):
         Active_Parameter_Check[names] = values

    #Active parameter names packed to list
    Active_Parameters = []
    for i, j in zip(Parameter_Names, Active_Parameter_Check_Values):
        if j == 1:
            Active_Parameters.append(i)
        else:
            continue
   
    
    #2)Merge Default Parameter Values only for Active Parameters
    #Creation of Default Parameter Values Dict
    Def_Parameters = {}
    for i, j in Default_Parameters.items():
        if i in Active_Parameters:
            Def_Parameters[i] = j
        else: continue
    #Merge Default with Active Dict
    Valid_Parameters = Misc.Dictionary_Merge(Def_Parameters, Parameters)

    #3)Preallocation
    #ORDER OF FLUXES: ED, QD, S1, QS, S2, ΔEP, ES, ETsim, S3, QI, S4, PERC, SMsim, Y1, QB, Y2, QOUT, Ysim, Qsim
    Sim_Length = len(Input_TS[0])
    Max_Fluxes = 19
    Flux_Matrix = np.zeros([Max_Fluxes, Sim_Length])
    Input_Array_Rows = Input_TS.shape[0]

    #Check for Pumping/Irrigation Data
    if Input_Array_Rows == 3:
        Check_PUMP = 1
    else: Check_PUMP = 0

    #4)Unpacking to local variables
    Epsilon = Valid_Parameters.get("ε",-9999)
    k = Valid_Parameters.get("κ",-9999)
    K = Valid_Parameters.get("K",-9999)
    H1 = Valid_Parameters.get("H1",-9999)
    Lamda = Valid_Parameters.get("λ",-9999)
    Mew = Valid_Parameters.get("μ",-9999)
    H2 = Valid_Parameters.get("H2",-9999)
    Xi = Valid_Parameters.get("ξ",-9999)
    Fi = Valid_Parameters.get("φ",-9999)
    S0 = Valid_Parameters.get("S0",-9999)
    Y0 = Valid_Parameters.get("Y0",-9999)
    Used_Parameters = [Epsilon, k, K, H1, Lamda, Mew, H2, Xi, Fi, S0, Y0]

    #5)Model
    for i in range(0,Sim_Length,1):
        #1)Direct Evapotranspiration (ED)
        if Active_Parameter_Check["Check_ε"]:
            Flux_Matrix[0][i] = min(Epsilon*Input_TS[0][i], Input_TS[1][i]) # EDt = min(ε*Pt,PETt)
        else:
            Flux_Matrix[0][i] = min(Input_TS[0][i], Input_TS[1][i]) # EDt = min(Pt,PETt)
        #2)Direct Runoff (QD)
        if Active_Parameter_Check["Check_κ"]:
            Flux_Matrix[1][i] = k*(Input_TS[0][i]-Flux_Matrix[0][i]) # QDt = κ*(Pt-EDt)
            if Active_Parameter_Check["Check_ε"]==0:
                Flux_Matrix[0][i] = min(Input_TS[0][i]-Flux_Matrix[1][i], Input_TS[1][i]) #EDt = min(Pt-QD,PET) εαν δεν είναι ενεργοποιημένη η ε
            else:pass
        else: pass
        #3)Soil Moisture 1 (S1)
        if i == 0:
            Flux_Matrix[2][i] = S0+Input_TS[0][i]-Flux_Matrix[0][i]- Flux_Matrix[1][i] # St = S0+Pt-EDt-QDt
        else:
            Flux_Matrix[2][i] = Flux_Matrix[12][i-1]+Input_TS[0][i]-Flux_Matrix[0][i]- Flux_Matrix[1][i] # St = St-1+Pt-EDt-QDt
        #4)Saturation Runoff (QS)
        if Active_Parameter_Check["Check_K"]:
            Flux_Matrix[3][i] = max(0, Flux_Matrix[2][i]-K) # QSt = max(0,S1-K)
        else: pass
        #5)Soil Moisture 2 (S2)
        Flux_Matrix[4][i] = Flux_Matrix[2][i]-Flux_Matrix[3][i] # S2 = S1-QS
        #6)Evaporative Deficit (ΔEP)
        Flux_Matrix[5][i] = Input_TS[1][i]-Flux_Matrix[0][i] #ΔEP = PETt-EDt
        #7) Soil Evapotranspiraiton (ES)
        if Active_Parameter_Check["Check_K"]:
            Flux_Matrix[6][i] = Flux_Matrix[4][i]*(1-mt.exp(-Flux_Matrix[5][i]/K)) # ESt = S2*(1-EXP(-ΔEPt/K))
        else:pass
        #8)!!!!!Total Evapotranspiration(ETsim)!!!!!
        Flux_Matrix[7][i] = Flux_Matrix[6][i]+ Flux_Matrix[0][i] # ETsim = EDt + ESt
        #9) Soil Moisture 3 (S3)
        Flux_Matrix[8][i] = Flux_Matrix[4][i]-Flux_Matrix[6][i] # S3 = S2-ESt
        #10) Interflow Runoff (QI)
        if Active_Parameter_Check["Check_λ"] and Active_Parameter_Check["Check_H1"]:
            Flux_Matrix[9][i] = max(0, Lamda*(Flux_Matrix[8][i]-H1)) # QIt = max(0, λ*(S3-H1))
        elif Active_Parameter_Check["Check_λ"]:
            Flux_Matrix[9][i] = max(0, Lamda*(Flux_Matrix[8][i]))# QIt = max(0, λ*S3)
        else:pass
        #11) Soil Moisture 4 (S4)
        Flux_Matrix[10][i] = Flux_Matrix[8][i]-Flux_Matrix[9][i] # S4 = S3-QIt
        #12) Percolation (PERC)
        if Active_Parameter_Check["Check_μ"]:
            Flux_Matrix[11][i] = Mew*Flux_Matrix[10][i] # PERCt = μ*S4
        else:pass
        #13)!!!!!Soil Moisture(SMsim)!!!!!
        Flux_Matrix[12][i] = max(Flux_Matrix[10][i]- Flux_Matrix[11][i],0) # SMsim = max(S4-PERCt,0)
        #14) Groundwater 1 (Y1)
        if Check_PUMP:
            if i == 0:
                Flux_Matrix[13][i] = max(0, Y0+Flux_Matrix[11][i]-Input_TS[2][i]) # Y1 = max(0, Y0+PERCt-PUMPt)
            else:
                Flux_Matrix[13][i] = max(0, Flux_Matrix[17][i-1]+Flux_Matrix[11][i]-Input_TS[2][i]) # Y1 = max(0, Yt-1+PERCt-PUMPt)
        else:
            if i == 0:
                Flux_Matrix[13][i] = max(0, Y0+Flux_Matrix[11][i]) # Y1 = max(0, Y0+PERCt)
            else:
                Flux_Matrix[13][i] = max(0, Flux_Matrix[17][i-1]+Flux_Matrix[11][i]) # Y1 = max(0, Yt-1+PERCt)
        #15) Baseflow (QB)
        if Active_Parameter_Check["Check_ξ"] and Active_Parameter_Check["Check_H2"]:
            Flux_Matrix[14][i] = max(0, Xi*(Flux_Matrix[13][i]-H2)) # QBt = max(0, ξ*(Y1-H2))
        elif Active_Parameter_Check["Check_ξ"]:
            Flux_Matrix[14][i] = max(0, Xi*(Flux_Matrix[13][i])) # QBt = max(0, ξ*Y1))
        else:pass
        #16) Groundwater 2 (Y2)
        Flux_Matrix[15][i] = Flux_Matrix[13][i]-Flux_Matrix[14][i] # Y2 = Y1-QBT
        #17) Groundwater Losses (QOUT)
        if Active_Parameter_Check["Check_φ"]:
            Flux_Matrix[16][i] = Fi* Flux_Matrix[15][i] # QOUTt = φ*Y2
        else:pass
        #18) !!!!!Groundwater(Ysim)!!!!!
        Flux_Matrix[17][i] =  Flux_Matrix[15][i]-Flux_Matrix[16][i] # Ysim = Y2-QOUTt
        #19)!!!!!Runoff(Qsim)!!!!!
        Flux_Matrix[18][i] = Flux_Matrix[1][i]+ Flux_Matrix[3][i]+Flux_Matrix[9][i]+Flux_Matrix[14][i] # Qsim = QDt+QSt+QIt+QBt
            

    #6)Group in OUTPUT Arrays
    Main_Result_Array = np.array([Flux_Matrix[18], Flux_Matrix[12], Flux_Matrix[7]]) #Qsim,SMsim,ETsim
    Secondary_Runoff_Array = np.array([Flux_Matrix[1], Flux_Matrix[3], Flux_Matrix[9], Flux_Matrix[14],  Flux_Matrix[16]]) #QD,QS,QI,QB,QOUT
    Secondary_Fluxes_Array = np.array([Flux_Matrix[0], Flux_Matrix[6], Flux_Matrix[17]]) #ED, ES, Ysim

    return Main_Result_Array, Secondary_Runoff_Array, Secondary_Fluxes_Array


def Zygos_Wrapper_Single_Objective(Goal_Function, Input_TS, Evaluation_TS, Parameters, Active_Parameters, Default_Parameters, Variable, ET_Ratio=0, Alternating=0, Time_Array=0):
    '''Function που λειτουγεί ως wrapper για βελτιστοποίηση, ανάλυση ευαισθησίας-αβεβαιότητας. Παίρνει τα πλήρη Input του Ζυγού, των στοχικών συναρτήσεων και άλλων τυχών
       μετασχηματισμών και γυρνάει σαν scalar το σκόρ μιας στοχικής ή το λεξικό με τα σκόρ όλων των στοχικών(Goal_Function.Test_All)-ΟΧΙ ΓΙΑ ΒΑΘΜΟΝΟΜΗΣΗ ΚΛΠ ΣΤΗΝ ΔΕΥΤΕΡΗ ΠΕΡΙΠΤΩΣΗ!!
       INPUTS: 1) Goal_Function = Το function της επιθυμητής στοχικής απο τό Goal_Functions.py
               2) Input_TS = Numpy Array της μορφής(rows) | Precipitaion_TS/PET_TS/Irrigation_TS(Optional)
               3) Evaluation_TS = Numpy Array της μορφής(rows) | Qobs_TS/SM_TS/ETA_TS
               4) Parameters = Λεξικό που περιέχει τις παραμέτρους του μοντέλου & τις αρχικές συνθήκες
               5) Active_Parameters = Λεξικό που δείχνει ποιές παράμετροι είναι ενεργές της μορφής | ε:0, κ:1 | 0=Ανενεργή, 1=Ενεργή
               6) Default_Parameters = Λεξικό που εμπεριέχει τις default τιμές των παραμέτρων του μοντέλου (Και για τις 9 & Αρχικές συνθήκες)
               7) Variable = String που καθορίζει ποιά είναι η μεταβλητή βάσει της οποίας θα γίνει η βαθμονόμηση |"Q"=Απορροή, "SM" = Εδαφική Υγρασία, "ET"=Πραγματική Εξατμισοδιαπνοή
               8) ET_Ratio (OPTIONAL)= Εάν οριστεί ως 1 τότε υπολογίζεται ο λόγος ETA/PET για observed και simulated δεδομένα μέσω ET_Ratio από Misc_Functions.py. Για τιμή 1 default βαθμονόμηση για ET_Ratio |1=Ενεργό, 0=Ανενεργό
               9) Alternating (OPTIONAL)= Μεταβλητή που καθορίζει τον τρόπο που διαχωρίζονται τα δεδομένα για Βαθμονόμηση/Επαλήθευση | 0 = Βαθμονόμηση σε ολόκληρη την χρονοσειρά, 1 = Βαθμονόμηση για μονά έτη, 2 = Βαθμονόμηση για ζυγά έτη, 3 = Βαθμονόμηση για μονά έτη & μόνο υγρούς μήνες, 4 = Βαθμονόμηση για ζυγά έτη & μόνο υγρούς μήνες
               10) Time_Array (OPTIONAL) = NumPy Array που εμπεριέχει τις ημερομηνίες της χρονοσειράς
        OUTPUTS: 1) Scores = Scalar τιμή δείκτη στοχικής ενδιαφέροντος η λεξικό που περιέχει ως scalar τις τιμές όλων των στοχικών εαν χρησιμοποιηθεί Goal_Function.Test_All'''

    #===ΒΙΒΛΙΟΘΗΚΕΣ===
    #---Βασικές Βιβλιοθήκες---
    import numpy as np 
    #---Δικές μου βιβλιοθήκες---
    import Misc_Functions as Misc
    import Zygos as Zyg

    #Κύριο Script
    Main_Results, Secondary_Results, Extra_Results = Zyg.Zygos(Input_TS, Parameters, Active_Parameters, Default_Parameters)

    #Indexing για την εξεταζόμενη μεταβλητή
    Variable_Indexing = {"Q":0,"SM":1,"ET":2}


    if ET_Ratio == 0:
        #Επιλογή ημερομηνιών προς αξιολόγηση
        if Alternating > 0 and Alternating <5:
            Full_Sim_TS = Main_Results[Variable_Indexing[Variable]]
            Full_Eval_TS = Evaluation_TS[Variable_Indexing[Variable]]
            Flag = Misc.Make_Index(Time_Array,Alternating)
            #Επιλογή δεδομένων
            Merged_Sim = np.column_stack((Full_Sim_TS,Flag))
            Simulation = Merged_Sim[Merged_Sim[:,1]==1,0]

            Merged_Eval = np.column_stack((Full_Eval_TS,Flag))
            Evaluation = Merged_Eval[Merged_Eval[:,1]==1,0]

        elif Alternating == 0:
            Simulation = Main_Results[Variable_Indexing[Variable]]
            Evaluation = Evaluation_TS[Variable_Indexing[Variable]]
        else:
            print("Η μεταβλητή Alternating παίρνει τιμές 0, 1, 2, 3, 4")
        Score = Goal_Function(Evaluation,Simulation)
        return Score
    
    elif ET_Ratio == 1:
        #Επιλογή ημερομηνιών προς αξιολόγηση
        if Alternating > 0 and Alternating <5:
            Full_Simulated_Ratios = Misc.ET_Ratio(Input_TS[1],Main_Results[2])
            Full_Observed_Ratios = Misc.ET_Ratio(Input_TS[1],Evaluation_TS[2])
            Flag = Misc.Make_Index(Time_Array,Alternating)
            #Επιλογή δεδομένων
            Merged_Sim = np.column_stack((Full_Simulated_Ratios,Flag))
            Simulated_Ratios = Merged_Sim[Merged_Sim[:,1]==1,0]

            Merged_Eval = np.column_stack((Full_Observed_Ratios,Flag))
            Observed_Ratios = Merged_Eval[Merged_Eval[:,1]==1,0]

        elif Alternating == 0:
            Simulated_Ratios = Misc.ET_Ratio(Input_TS[1],Main_Results[2])
            Observed_Ratios = Misc.ET_Ratio(Input_TS[1],Evaluation_TS[2])
        else:
            print("Η μεταβλητή Alternating παίρνει τιμές 0, 1, 2, 3, 4")
        Score = Goal_Function(Observed_Ratios, Simulated_Ratios)
        return Score
    else: print(f"Το ET_Ratio παίρνει μόνο τιμές 0 ή 1")
    return None
    
def Zygos_Wrapper_Multi_Objective(Goal_Functions, Input_TS, Evaluation_TS, Parameters, Active_Parameters, Default_Parameters, Variables, ET_Ratio=0, Alternating=0, Time_Array=0):
    '''Function που λειτουγεί ως wrapper για πολυκρητηριακή βελτιστοποίηση. Παίρνει τα πλήρη Input του Ζυγού, των στοχικών συναρτήσεων και άλλων τυχών
       μετασχηματισμών και γυρνάει σαν λίστα με scalar το σκόρ των στοχικών που ορίστηκαν.
       INPUTS: 1) Goal_Functions = Λίστα που περιέχει τις στοχικές συναρτήσεις ενδιαφέροντος
               2) Input_TS = Numpy Array της μορφής(rows) | Precipitaion_TS/PET_TS/Irrigation_TS(Optional)
               3) Evaluation_TS = Numpy Array της μορφής(rows) | Qobs_TS/SM_TS/ETA_TS
               4) Parameters = Λεξικό που περιέχει τις παραμέτρους του μοντέλου & τις αρχικές συνθήκες
               5) Active_Parameters = Λεξικό που δείχνει ποιές παράμετροι είναι ενεργές της μορφής | ε:0, κ:1 | 0=Ανενεργή, 1=Ενεργή
               6) Default_Parameters = Λεξικό που εμπεριέχει τις default τιμές των παραμέτρων του μοντέλου (Και για τις 9 & Αρχικές συνθήκες)
               7) Variables = Λίστα με string που καθορίζει ποιά είναι η μεταβλητή βάσει της οποίας θα γίνει η βαθμονόμηση.  ΝΑ ΑΝΤΙΣΤΟΙΧΕΙ ΣΤΗΝ ΣΕΙΡΑ ΤΩΝ Goal_Function |"Q"=Απορροή, "SM" = Εδαφική Υγρασία, "ET"=Πραγματική Εξατμισοδιαπνοή
               8) ET_Ratios (OPTIONAL)= Λίστα με τιμές που ελέγχουν εαν εκτελείται ET_Ratio σε κάποιο Goal_Function.Εάν οριστεί ως 1 τότε υπολογίζεται ο λόγος ETA/PET για observed και simulated δεδομένα μέσω ET_Ratio από Misc_Functions.py. Για τιμή 1 default βαθμονόμηση για ET_Ratio |1=Ενεργό, 0=Ανενεργό
               9) Alternating (OPTIONAL)= Μεταβλητή που καθορίζει τον τρόπο που διαχωρίζονται τα δεδομένα για Βαθμονόμηση/Επαλήθευση | 0 = Βαθμονόμηση σε ολόκληρη την χρονοσειρά, 1 = Βαθμονόμηση για μονά έτη, 2 = Βαθμονόμηση για ζυγά έτη, 3 = Βαθμονόμηση για μονά έτη & μόνο υγρούς μήνες, 4 = Βαθμονόμηση για ζυγά έτη & μόνο υγρούς μήνες
               10) Time_Array (OPTIONAL) = NumPy Array που εμπεριέχει τις ημερομηνίες της χρονοσειράς
        OUTPUTS: 1) Scores = Scalar τιμή δείκτη στοχικής ενδιαφέροντος η λεξικό που περιέχει ως scalar τις τιμές όλων των στοχικών εαν χρησιμοποιηθεί Goal_Function.Test_All'''
    
    #===ΒΙΒΛΙΟΘΗΚΕΣ===
    #---Βασικές Βιβλιοθήκες---
    import numpy as np 
    #---Δικές μου βιβλιοθήκες---
    import Misc_Functions as Misc
    import Zygos as Zyg

    #Κύριο Script
    Main_Results, Secondary_Results, Extra_Results = Zyg.Zygos(Input_TS, Parameters, Active_Parameters, Default_Parameters)

    #Indexing για την εξεταζόμενη μεταβλητή
    Variable_Indexing = {"Q":0,"SM":1,"ET":2}
    if Alternating >= 0 and Alternating < 5:
        Alternating_List = [Alternating]*len(Goal_Functions)
    else:
        print("Η μεταβλητή Alternating παίρνει τιμές 0, 1, 2, 3, 4")

    if ET_Ratio == 0:
        ET_Ratios_List = [ET_Ratio]*len(Goal_Functions)
    else:
        ET_Ratios_List = ET_Ratio
        
    Scores = []

    for i, (gf,alt) in enumerate(zip(Goal_Functions,Alternating_List)):
        Variable = Variables[i]
        if ET_Ratios_List[i] == 0:
            #Επιλογή ημερομηνιών προς αξιολόγηση
            if alt > 0 and alt <5:
                Full_Sim_TS = Main_Results[Variable_Indexing[Variable]]
                Full_Eval_TS = Evaluation_TS[Variable_Indexing[Variable]]
                Flag = Misc.Make_Index(Time_Array,alt)
            #Επιλογή δεδομένων
                Merged_Sim = np.column_stack((Full_Sim_TS,Flag))
                Simulation = Merged_Sim[Merged_Sim[:,1]==1,0]

                Merged_Eval = np.column_stack((Full_Eval_TS,Flag))
                Evaluation = Merged_Eval[Merged_Eval[:,1]==1,0]

            elif alt == 0:
                Simulation = Main_Results[Variable_Indexing[Variable]]
                Evaluation = Evaluation_TS[Variable_Indexing[Variable]]
            else:
                print("Η μεταβλητή Alternating παίρνει τιμές 0, 1, 2, 3, 4")    
            Scores.append(gf(Evaluation,Simulation))

        elif ET_Ratios_List[i]==1:
            #Επιλογή ημερομηνιών προς αξιολόγηση
            if alt > 0 and alt <5:
                Full_Simulated_Ratios = Misc.ET_Ratio(Input_TS[1],Main_Results[2])
                Full_Observed_Ratios = Misc.ET_Ratio(Input_TS[1],Evaluation_TS[2])
                Flag = Misc.Make_Index(Time_Array,alt)
                #Επιλογή δεδομένων
                Merged_Sim = np.column_stack((Full_Simulated_Ratios,Flag))
                Simulated_Ratios = Merged_Sim[Merged_Sim[:,1]==1,0]

                Merged_Eval = np.column_stack((Full_Observed_Ratios,Flag))
                Observed_Ratios = Merged_Eval[Merged_Eval[:,1]==1,0]

            elif Alternating == 0:
                Simulated_Ratios = Misc.ET_Ratio(Input_TS[1],Main_Results[2])
                Observed_Ratios = Misc.ET_Ratio(Input_TS[1],Evaluation_TS[2])
            else:
                print("Η μεταβλητή Alternating παίρνει τιμές 0, 1, 2, 3, 4")
            Scores.append(gf(Observed_Ratios,Simulated_Ratios))

        else: print("Το ET_Ratio παίρνει μόνο τιμές 0 ή 1")

    return Scores
