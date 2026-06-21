import altair as alt
import matplotlib.pyplot as plt
import seaborn as sns
import streamlit as st
from processing.preprocessing import deal_with_missing_values


# Bar plot with Altair 
def altair_plot(chart_type: str, df):
	""" return altair plots """

	if chart_type == "Bar":
		fig = (
		alt.Chart(df).mark_bar().encode(
		x='Potability:O',
		y= 'count(Potability):O',
		color='Potability:N'
		).interactive()
		)
	
	return fig


# KDE Plot with Seaborn and Matplotlib 
def sns_plot(chart_type: str, df):
	if chart_type=="Kernel Density Estimate":

		st.write("### 🧪 Filter by pH Range")
		ph_min, ph_max = st.slider("Plage pH", 0.0, 14.0, (0.0, 14.0))
		df = df[(df["ph"] >= ph_min) & (df["ph"] <= ph_max)]
		st.caption(f"{len(df)} échantillons dans la plage pH [{ph_min:.1f} - {ph_max:.1f}]")
        
		non_potable = df.query("Potability == 0")
		potable     = df.query("Potability == 1")
            
		fig , ax = plt.subplots(3,3)
		#fig.suptitle("Kernel Density Estimate")
		sns.kdeplot(ax=ax[0,0], x=non_potable["Chloramines"],label='Non Potable')
		sns.kdeplot(ax=ax[0,0], x=potable["Chloramines"],label='Potable')
		sns.kdeplot(ax=ax[0,1], x=non_potable["Hardness"],label='Non Potable')
		sns.kdeplot(ax=ax[0,1], x=potable["Hardness"],label='Potable')
		sns.kdeplot(ax=ax[0,2], x=non_potable["Solids"],label='Non Potable')
		sns.kdeplot(ax=ax[0,2], x=potable["Solids"],label='Potable')
		#####
		sns.kdeplot(ax=ax[1,0], x=non_potable["ph"],label='Non Potable')
		sns.kdeplot(ax=ax[1,0], x=potable["ph"],label='Potable')
		sns.kdeplot(ax=ax[1,1], x=non_potable["Sulfate"],label='Non Potable')
		sns.kdeplot(ax=ax[1,1], x=potable["Sulfate"],label='Potable')
		sns.kdeplot(ax=ax[1,2], x=non_potable["Conductivity"],label='Non Potable')
		sns.kdeplot(ax=ax[1,2], x=potable["Conductivity"],label='Potable')
		######
		sns.kdeplot(ax=ax[2,0], x=non_potable["Organic_carbon"],label='Non Potable')
		sns.kdeplot(ax=ax[2,0], x=potable["Organic_carbon"],label='Potable')
		sns.kdeplot(ax=ax[2,1], x=non_potable["Trihalomethanes"],label='Non Potable')
		sns.kdeplot(ax=ax[2,1], x=potable["Trihalomethanes"],label='Potable')
		sns.kdeplot(ax=ax[2,2], x=non_potable["Turbidity"],label='Non Potable')
		sns.kdeplot(ax=ax[2,2], x=potable["Turbidity"],label='Potable')
		plt.tight_layout(pad=1)
		plt.legend(loc="lower right")
		st.pyplot(fig)
	
# creation du heatmap
def heatmap_plot(df, chart_type):
    # On vérifie chart_type (le texte) et non df
    if chart_type == "Heatmap":
        # On crée la figure
        fig, ax = plt.subplots(figsize=(10, 8))
        
        # On calcule la corrélation
        corr = df.corr()
        
        # On dessine
        sns.heatmap(corr, annot=True, cmap='coolwarm', fmt=".2f", ax=ax)
        plt.title('Corrélation entre les composants')
        
        return fig
    return None

# Create plots
def show_plot(df, chart_type):
	
	if chart_type == "Kernel Density Estimate":
		sns_plot(chart_type, df)
	elif chart_type == "Heatmap":
		fig = heatmap_plot(df, chart_type)
		st.pyplot(fig)
			
	else:
		plot = altair_plot(chart_type, df)
		st.altair_chart(plot, use_container_width=True)


# Plot of heatmap for missing values of a dataframe 
def plot(df):
	fig= plt.figure()
	plt.title('Missing Values Per Feature')
	nans = df.isna().sum().sort_values(ascending=False).to_frame()
	sns.heatmap(nans,annot=True,vmin=None,fmt='d',cmap='Blues')
	st.pyplot(fig)

	return fig

# Plot dataset after handling missing values
def plot_notmissing(df):
	df = deal_with_missing_values(df)
	fig = plot(df)

	return fig



