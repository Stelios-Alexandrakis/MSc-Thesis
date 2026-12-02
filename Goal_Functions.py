'''This .py contains all the goal functions used for calibration-validation, sensitivity and uncertainty analysis. Their formulation in mainly based on the libraty SPOTPY'''

def NSE(Observed_TS, Simulated_TS):
    '''Returns as a Scalar the Nash-Sutcliffe Efficiency score
       INPUTS: 1) Observed_TS = NumPy Array containing the observed TS for the examined period
               2) Simulated_TS = NumPy Array containing the simulated TS for the examined period
       OUTPUTS:1) Score = Scalar of the NSE score'''
    #===LIBRARIES===
    #---Main---
    import spotpy as sp

    #Main Script
    Score = sp.objectivefunctions.nashsutcliffe(Observed_TS, Simulated_TS)
    return float(Score)

def NSEsqrt(Observed_TS, Simulated_TS):
    '''Returns as a Scalar the Nash-Sutcliffe Efficiency score after the values of the two used TS have been raised to the 0.5
       INPUTS: 1) Observed_TS = NumPy Array containing the observed TS for the examined period
               2) Simulated_TS = NumPy Array containing the simulated TS for the examined period
       OUTPUTS:1) Score = Scalar of the NSE score calculated using square root values'''
    #===LIBRARIES===
    #---Main---
    import spotpy as sp
    import math as mt

    #Main Script
    #Root transformation
    Transformed_Observed_TS = []
    Transformed_Simulated_TS = []
    for i,j in zip(Observed_TS,Simulated_TS):
        _x1 = mt.sqrt(i)
        _x2 = mt.sqrt(j)
        Transformed_Observed_TS.append(_x1)
        Transformed_Simulated_TS.append(_x2)
    #Score Calculation
    Score = sp.objectivefunctions.nashsutcliffe(Transformed_Observed_TS, Transformed_Simulated_TS)
    return float(Score)

def KGE(Observed_TS, Simulated_TS):
    '''Returns as a Scalar the Kling-Gupta Efficiency score
       INPUTS: 1) Observed_TS = NumPy Array containing the observed TS for the examined period
               2) Simulated_TS = NumPy Array containing the simulated TS for the examined period
       OUTPUTS:1) Score = Scalar of the KGE score'''
    #===LIBRARIES===
    #---Main---
    import spotpy as sp

    #Main Script
    Score = sp.objectivefunctions.kge(Observed_TS, Simulated_TS)
    return float(Score)

def RMSE(Observed_TS, Simulated_TS):
    '''Returns as a Scalar the Root Mean Squared Error (RMSE) score
       INPUTS: 1) Observed_TS = NumPy Array containing the observed TS for the examined period
               2) Simulated_TS = NumPy Array containing the simulated TS for the examined period
       OUTPUTS:1) Score = Scalar of the RMSE score'''
    #===LIBRARIES===
    #---Main---
    import spotpy as sp

    #Main Script
    Score = sp.objectivefunctions.rmse(Observed_TS, Simulated_TS)
    return float(Score)

def ubRMSE(Observed_TS, Simulated_TS):
    '''Returns as a Scalar the Unbiased Root Mean Square Error. i.e. ubRMSE = sqrt(RMSE^2-Bias^2)
       INPUTS: 1) Observed_TS = NumPy Array containing the observed TS for the examined period
               2) Simulated_TS =  NumPy Array containing the simulated TS for the examined period
       OUTPUTS:1) Score = Scalar of the ubRMSE score'''
    #===LIBRARIES===
    #---Main---
    import spotpy as sp
    import math as mt

    #Main Script
    RMSE = sp.objectivefunctions.rmse(Observed_TS, Simulated_TS)
    Bias = sp.objectivefunctions.bias(Observed_TS, Simulated_TS)
    Score = mt.sqrt((RMSE**2)-(Bias**2))
    return float(Score)

def NRMSE(Observed_TS, Simulated_TS):
    '''Returns as a Scalar the Normalized Root Mean Square Error. i.e. NRMSE = NRMSE/Range, where range = max_obs - min_obs
       INPUTS: 1) Observed_TS = NumPy Array containing the observed TS for the examined period
               2) Simulated_TS =  NumPy Array containing the simulated TS for the examined period
       OUTPUTS:1) Score = Scalar of the NRMSE score'''
    #===LIBRARIES===
    #---Main---
    import spotpy as sp
    import numpy as np

    #Main Script
    RMSE = sp.objectivefunctions.rmse(Observed_TS, Simulated_TS)
    Max = max(Observed_TS)
    Min = min(Observed_TS)
    Difference = Max-Min
    try:
        Score = RMSE/Difference
    except ZeroDivisionError:
        print("Calculation could not be excecuted. Denominator value cannot be zero")
    except:
        print("Calculation could not be excecuted")
    return float(Score)


def Correlation_Coefficient(Observed_TS, Simulated_TS):
    '''Returns as a Scalar the Correlation Coefficient value
       INPUTS: 1) Observed_TS = NumPy Array containing the observed TS for the examined period
               2) Simulated_TS = NumPy Array containing the simulated TS for the examined period
       OUTPUTS:1) Score = Scalar of the Correlation Coefficient score'''
    #===LIBRARIES===
    #---Main---
    import spotpy as sp
    import math as mt

    #Main Script
    Score = sp.objectivefunctions.correlationcoefficient(Observed_TS, Simulated_TS)
    return float(Score)

def Test_All(Observed_TS, Simulated_TS):
    '''Function that calculated all goal functions in this .py
       INPUTS: 1) Observed_TS = NumPy Array containing the observed TS for the examined period
               2) Simulated_TS = NumPy Array containing the simulated TS for the examined period
       OUTPUTS:1) Score_Dict = Dictionary cintaining scalar values for each goal function key'''
    #===LIBRARIES===
    ##---Main---
    import Goal_Functions as GF

    #Main Script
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


