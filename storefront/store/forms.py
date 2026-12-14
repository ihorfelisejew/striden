from django import forms


class ReviewForm(forms.Form):
    author_name = forms.CharField(min_length=2, max_length=80, label='Your name',
        widget=forms.TextInput(attrs={'autocomplete':'name','placeholder':'Your name'}))
    rating = forms.TypedChoiceField(choices=[(str(n),str(n)) for n in range(5,0,-1)], coerce=int,
        label='Your rating', widget=forms.RadioSelect)
    text = forms.CharField(min_length=10, max_length=5000, label='Your review',
        widget=forms.Textarea(attrs={'rows':4,'placeholder':'How did it feel, fit or perform? Share your experience.'}))


class CheckoutForm(forms.Form):
    full_name = forms.CharField(max_length=120, label='Full name', widget=forms.TextInput(attrs={'autocomplete':'name'}))
    email = forms.EmailField(label='Email address', widget=forms.EmailInput(attrs={'autocomplete':'email'}))
    address = forms.CharField(max_length=240, label='Street address', widget=forms.TextInput(attrs={'autocomplete':'street-address'}))
    city = forms.CharField(max_length=100, widget=forms.TextInput(attrs={'autocomplete':'address-level2'}))
    postal_code = forms.CharField(max_length=24, label='Postal code', widget=forms.TextInput(attrs={'autocomplete':'postal-code'}))
    country = forms.CharField(max_length=80, initial='United States', widget=forms.TextInput(attrs={'autocomplete':'country-name'}))
