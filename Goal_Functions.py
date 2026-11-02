'''Αυτό το .py εμπεριέχει όλα τα Function των στοιχκών συναρτήσεων που θα χρησιμοποιηθούν για βαθμονόμηση, ανάλυση ευαισθησίας, ανάλυση αβεβαιότητας και επαλήθευση με τη
χρήση της βιβλιοθήκης SPOTPY'''

def NSE(Observed_TS, Simulated_TS):
    '''Γυρνάει ως Scalar την στοχική συνάρτηση Nash-Sutcliffe Efficiency με την κλασσική της μορφή μέσω SPOTPY
       INPUTS: 1) Observed_TS = NumPy Array που περιέχει την χρονοσειρά των παρατηρήσεων για την εξεταζόμενη περίοδο
               2) Simulated_TS = NumPy Array που περιέχει την χρονοσειρά των προσομοιωμένων τιμών για την εξεταζόμενη περίοδο'''
    #===ΒΙΒΛΙΟΘΗΚΕΣ===
    #---Βασικές Βιβλιοθήκες---
    import spotpy as sp

    #Κύριο Script
    Score = sp.objectivefunctions.nashsutcliffe(Observed_TS, Simulated_TS)
    return float(Score)

def NSEsqrt(Observed_TS, Simulated_TS):
    '''Γυρνάει ως Scalar την στοχική συνάρτηση Nash-Sutcliffe Efficiency με την κλασσική της μορφή για τις ρίζες των χρονοσειρών μέσω SPOTPY
       INPUTS: 1) Observed_TS = NumPy Array που περιέχει την χρονοσειρά των παρατηρήσεων για την εξεταζόμενη περίοδο
               2) Simulated_TS = NumPy Array που περιέχει την χρονοσειρά των προσομοιωμένων τιμών για την εξεταζόμενη περίοδο
       OUTPUTS:1) Score = Τιμή του δείκτη NSE για τις τετραγωνικές ρίζες των χρονοσειρών ως Scalar'''
    #===ΒΙΒΛΙΟΘΗΚΕΣ===
    #---Βασικές Βιβλιοθήκες---
    import spotpy as sp
    import math as mt

    #Κύριο Script
    #Μετατροπή σε ρίζες
    Transformed_Observed_TS = []
    Transformed_Simulated_TS = []
    for i,j in zip(Observed_TS,Simulated_TS):
        _x1 = mt.sqrt(i)
        _x2 = mt.sqrt(j)
        Transformed_Observed_TS.append(_x1)
        Transformed_Simulated_TS.append(_x2)
    #Υπολογισμός Score
    Score = sp.objectivefunctions.nashsutcliffe(Transformed_Observed_TS, Transformed_Simulated_TS)
    return float(Score)

def KGE(Observed_TS, Simulated_TS):
    '''Γυρνάει ως Scalar την στοχική συνάρτηση Kling-Gupta Efficiency με την κλασσική της μορφή  μέσω SPOTPY
       INPUTS: 1) Observed_TS = NumPy Array που περιέχει την χρονοσειρά των παρατηρήσεων για την εξεταζόμενη περίοδο
               2) Simulated_TS = NumPy Array που περιέχει την χρονοσειρά των προσομοιωμένων τιμών για την εξεταζόμενη περίοδο
       OUTPUTS:1) Score = Τιμή του δείκτη KGE ως Scalar'''
    #===ΒΙΒΛΙΟΘΗΚΕΣ===
    #---Βασικές Βιβλιοθήκες---
    import spotpy as sp

    #Κύριο Script
    Score = sp.objectivefunctions.kge(Observed_TS, Simulated_TS)
    return float(Score)

def RMSE(Observed_TS, Simulated_TS):
    '''Γυρνάει ως Scalar την στοχική συνάρτηση Root Mean Square Error μέσω SPOTPY
       INPUTS: 1) Observed_TS = NumPy Array που περιέχει την χρονοσειρά των παρατηρήσεων για την εξεταζόμενη περίοδο
               2) Simulated_TS = NumPy Array που περιέχει την χρονοσειρά των προσομοιωμένων τιμών για την εξεταζόμενη περίοδο
       OUTPUTS:1) Score = Τιμή του δείκτη RMSE ως Scalar'''
    #===ΒΙΒΛΙΟΘΗΚΕΣ===
    #---Βασικές Βιβλιοθήκες---
    import spotpy as sp

    #Κύριο Script
    Score = sp.objectivefunctions.rmse(Observed_TS, Simulated_TS)
    return float(Score)

def ubRMSE(Observed_TS, Simulated_TS):
    '''Γυρνάει ως Scalar την στοχική συνάρτηση Unbiased Root Mean Square Error μέσω SPOTPY
       INPUTS: 1) Observed_TS = NumPy Array που περιέχει την χρονοσειρά των παρατηρήσεων για την εξεταζόμενη περίοδο
               2) Simulated_TS = NumPy Array που περιέχει την χρονοσειρά των προσομοιωμένων τιμών για την εξεταζόμενη περίοδο
       OUTPUTS:1) Score = Τιμή του δείκτη ubRMSE ως Scalar'''
    #===ΒΙΒΛΙΟΘΗΚΕΣ===
    #---Βασικές Βιβλιοθήκες---
    import spotpy as sp
    import math as mt

    #Κύριο Script
    RMSE = sp.objectivefunctions.rmse(Observed_TS, Simulated_TS)
    Bias = sp.objectivefunctions.bias(Observed_TS, Simulated_TS)
    Score = mt.sqrt((RMSE**2)-(Bias**2))
    return float(Score)

def NRMSE(Observed_TS, Simulated_TS):
    '''Γυρνάει ως Scalar την στοχική συνάρτηση Normalized Root Mean Square Error μέσω SPOTPY
       INPUTS: 1) Observed_TS = NumPy Array που περιέχει την χρονοσειρά των παρατηρήσεων για την εξεταζόμενη περίοδο
               2) Simulated_TS = NumPy Array που περιέχει την χρονοσειρά των προσομοιωμένων τιμών για την εξεταζόμενη περίοδο
       OUTPUTS:1) Score = Τιμή του δείκτη NRMSE ως Scalar'''
    #===ΒΙΒΛΙΟΘΗΚΕΣ===
    #---Βασικές Βιβλιοθήκες---
    import spotpy as sp
    import numpy as np

    #Κύριο Script
    RMSE = sp.objectivefunctions.rmse(Observed_TS, Simulated_TS)
    Max = max(Observed_TS)
    Min = min(Observed_TS)
    Difference = Max-Min
    try:
        Score = RMSE/Difference
    except ZeroDivisionError:
        print("ΔΕΝ ΗΤΑΝ ΔΥΝΑΤΟΣ Ο ΥΠΟΛΟΓΙΣΜΟΣ ΛΟΓΩ ΜΗΔΕΝΙΚΟΥ ΠΑΡΟΝΟΜΑΣΤΗ")
    except:
        print("ΔΕΝ ΗΤΑΝ ΔΥΝΑΤΟΣ Ο ΥΠΟΛΟΓΙΣΜΟΣ")
    return float(Score)


def Correlation_Coefficient(Observed_TS, Simulated_TS):
    '''Γυρνάει ως Scalar την στοχική συνάρτηση R μέσω SPOTPY
       INPUTS: 1) Observed_TS = NumPy Array που περιέχει την χρονοσειρά των παρατηρήσεων για την εξεταζόμενη περίοδο
               2) Simulated_TS = NumPy Array που περιέχει την χρονοσειρά των προσομοιωμένων τιμών για την εξεταζόμενη περίοδο
       OUTPUTS:1) Score = Τιμή του δείκτη R ως Scalar'''
    #===ΒΙΒΛΙΟΘΗΚΕΣ===
    #---Βασικές Βιβλιοθήκες---
    import spotpy as sp
    import math as mt

    #Κύριο Script
    Score = sp.objectivefunctions.correlationcoefficient(Observed_TS, Simulated_TS)
    return float(Score)

def Test_All(Observed_TS, Simulated_TS):
    '''Function που υπολογίζει όλες τις άλλες στοχικές αυτού του .py
       INPUTS: 1) Observed_TS = NumPy Array που περιέχει την χρονοσειρά των παρατηρήσεων για την εξεταζόμενη περίοδο
               2) Simulated_TS = NumPy Array που περιέχει την χρονοσειρά των προσομοιωμένων τιμών για την εξεταζόμενη περίοδο
       OUTPUTS:1) Score_Dict = Λεξικό που εμπεριέχει κάθε scalar τιμή δείκτη αυτού του .py'''
    #===ΒΙΒΛΙΟΘΗΚΕΣ===
    ##---Δικές μου βιβλιοθήκες---
    import Goal_Functions as GF

    #Κύριο Script
    NSE = GF.NSE(Observed_TS, Simulated_TS)
    NSEsqrt = GF.NSEsqrt(Observed_TS, Simulated_TS)
    KGE = GF.KGE(Observed_TS, Simulated_TS)
    RMSE = GF.RMSE(Observed_TS, Simulated_TS)
    ubRMSE = GF.ubRMSE(Observed_TS, Simulated_TS)
    NRMSE = GF.NRMSE(Observed_TS, Simulated_TS)
    R = GF.Correlation_Coefficient(Observed_TS, Simulated_TS)

    Score_Dict = {
        "NSE": NSE,
        "NSEsqrt": NSEsqrt,
        "KGE": KGE,
        "RMSE": RMSE,
        "ubRMSE": ubRMSE,
        "NRMSE": NRMSE,
        "R": R}
    
    return Score_Dict


