using Microsoft.AspNetCore.Http.Features;
using Microsoft.AspNetCore.Server.Kestrel.Core;
using Microsoft.Extensions.Options;
using MVisionAIPlatform.Api.Endpoints;
using MVisionAIPlatform.Api.ErrorHandling;
using MVisionAIPlatform.Api.Middleware;
using MVisionAIPlatform.Api.Options;
using MVisionAIPlatform.Application;
using MVisionAIPlatform.Infrastructure;
using MVisionAIPlatform.Infrastructure.VisionEngine;
using MVisionAIPlatform.Shared.Constants;

var builder = WebApplication.CreateBuilder(args);

builder.Services.AddApplication();
builder.Services.AddInfrastructure(builder.Configuration);

builder.Services.AddOptions<InspectionOptions>()
    .BindConfiguration(InspectionOptions.SectionName)
    .ValidateDataAnnotations()
    .ValidateOnStart();
builder.Services.AddOptions<CorsSettings>().BindConfiguration(CorsSettings.SectionName);

// Dung lượng multipart tối đa theo cấu hình (lớn nhất giữa một ảnh và một batch, cộng phần dư); từng endpoint tự kiểm giới hạn của mình.
builder.Services.AddOptions<Microsoft.AspNetCore.Http.Features.FormOptions>()
    .Configure<IOptions<VisionEngineOptions>, IOptions<InspectionOptions>>((form, engine, batch) =>
        form.MultipartBodyLengthLimit = Math.Max(engine.Value.MaxImageBytes, batch.Value.MaxBatchBytes)
            + UploadRules.MultipartOverheadBytes);

builder.Services.AddCors();
builder.Services.AddOptions<Microsoft.AspNetCore.Cors.Infrastructure.CorsOptions>()
    .Configure<IOptions<CorsSettings>>((cors, settings) =>
    {
        var origins = settings.Value.AllowedOrigins;
        if (origins.Length > 0)
        {
            cors.AddDefaultPolicy(policy => policy
                .WithOrigins(origins)
                .AllowAnyHeader()
                .AllowAnyMethod()
                .WithExposedHeaders(HeaderNames.CorrelationId));
        }
    });

builder.Services.AddProblemDetails();
builder.Services.AddExceptionHandler<ApiExceptionHandler>();
builder.Services.AddOpenApi();

var app = builder.Build();

app.UseMiddleware<CorrelationIdMiddleware>();
app.UseExceptionHandler();
app.UseCors();

if (app.Environment.IsDevelopment())
{
    app.MapOpenApi();
}

app.MapHealthEndpoints();
app.MapInspectionEndpoints();
app.MapBatchEndpoints();

app.Run();

public partial class Program;
